"""F125/F126: bicovalent adducts whose second residue is NOT a Cys (PROJECT 13.1).

PDB survey (2026-11-12, F125): no metal-free cofactor has a real bicovalent
adduct with a second residue other than Cys. Bicovalent flavins are all
8alpha-N1-His + 6-S-Cys (BBE, GOOX, AknOx, ChitO, ...) and doubly bound bilins,
Cys + Cys. What was generalised:

  * which residue stays as a separate unit comes from a table
    (`covalent.SEGUNDO`: ff14SB parent and charge), not from "it is a Cys";
  * `--covalent-fuse` chooses which residue is fused with the cofactor; with
    3D2H that leaves the His separate (bound through ND1), which is the real
    case that exercises the "second residue that is not Cys" route;
  * both pieces are built with the neighbour from the other unit as a
    SUBSTITUENT: the imidazole tautomer shifts (F43) and the H that the bond
    replaces is not added, instead of assuming there is exactly one;
  * F126: the improper of the aromatic C that receives the bond is corrected
    at every crossing, not only at the second one.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from molechestra import covalent, pdbio
from molechestra.errors import PreflightError, StageError


def _r(resseq, resname, atom_res, atom_cof, chain="A"):
    return {"chain": chain, "resseq": resseq, "resname": resname,
            "atom_res": atom_res, "atom_cof": atom_cof, "union": None}


def _ad(*residues):
    return covalent.Adduct("FAD", "A", 600, list(residues),
                           covalent.BICOVALENT_RESNAME)


HIS = _r(104, "HIS", "ND1", "C8M")
CYS = _r(166, "CYS", "SG", "C6")


# --------------------------------------------------------------------------- #
# The second-residue table                                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("res,atom,expected", [
    ("CYS", "SG", ("CYX", 0)), ("CYM", "SG", ("CYX", 0)),
    ("HIS", "ND1", ("HID", 0)), ("HIS", "NE2", None), ("HIE", "NE2", None),
    ("HIE", "ND1", ("HID", 0)),
    ("TYR", "OH", None), ("LYS", "NZ", None), ("ASP", "OD1", None),
    ("SER", "OG", None), ("HIS", "CE1", None)])
def test_second_residue_parent(res, atom, expected):
    assert covalent.second_parent(res, atom) == expected


def test_without_request_cys_stays_apart_and_without_cys_the_supported_one():
    assert [r["resname"] for r in
            covalent.order_bicovalent(_ad(CYS, HIS)).residues] == \
        ["HIS", "CYS"]
    tyr = _r(200, "TYR", "OH", "C6")
    assert [r["resname"] for r in
            covalent.order_bicovalent(_ad(HIS, tyr)).residues] == \
        ["TYR", "HIS"]


def test_covalent_fuse_decides_which_residue_is_fused():
    ad = covalent.choose_fusion(_ad(HIS, CYS), "A:166")
    assert [r["resname"] for r in ad.residues] == ["CYS", "HIS"]
    covalent.check(ad, SimpleNamespace())          # the His separate: supported
    assert covalent.choose_fusion(_ad(HIS, CYS), None).residues[0] is HIS


@pytest.mark.parametrize("spec,pattern", [("166", "malformed"),
                                         ("A:999", "Available")])
def test_covalent_fuse_bad_request_aborts(spec, pattern):
    with pytest.raises(PreflightError, match=pattern):
        covalent.choose_fusion(_ad(HIS, CYS), spec)


def test_unsupported_second_aborts_in_separate_and_offers_the_other_partition():
    """His + Tyr asking to fuse the His: the Tyr would stay separate and it is
    not verified. It aborts in `separate` (not in `param`) and offers the
    partition that does work."""
    tyr = _r(200, "TYR", "OH", "C6")
    ad = covalent.choose_fusion(_ad(HIS, tyr), "A:104")
    with pytest.raises(StageError) as e:
        covalent.check(ad, SimpleNamespace())
    msg = str(e.value)
    assert "TYR200@OH" in msg and "--covalent-fuse A:200" in msg
    assert "--no-covalent" in msg


def test_his_apart_via_ne2_aborts_in_separate_with_instructions():
    """F125 review: a His bound through NE2 (it would be HIE) has no real
    structure behind it, so it is not in the table. If it would stay separate,
    it aborts in `separate` and offers to fuse it (the Cys stays separate)."""
    his_ne2 = _r(104, "HIS", "NE2", "C8M")
    ad = covalent.choose_fusion(_ad(his_ne2, CYS), "A:166")
    with pytest.raises(StageError) as e:
        covalent.check(ad, SimpleNamespace())
    msg = str(e.value)
    assert "HIS104@NE2" in msg and "--covalent-fuse A:104" in msg
    assert "--no-covalent" in msg
    # without a request the Cys stays separate and there is nothing to abort
    covalent.check(covalent.order_bicovalent(_ad(his_ne2, CYS)),
                      SimpleNamespace())


def test_none_supported_aborts_without_offering_a_partition():
    ad = _ad(_r(10, "TYR", "OH", "C6"), _r(50, "LYS", "NZ", "C8M"))
    with pytest.raises(StageError) as e:
        covalent.check(ad, SimpleNamespace())
    assert "--no-covalent" in str(e.value)
    assert "--covalent-fuse" not in str(e.value)


# --------------------------------------------------------------------------- #
# Building with the neighbour as a substituent                                 #
# --------------------------------------------------------------------------- #
CIF_HIS_BONDS = [
    ("N", "CA", 1), ("CA", "C", 1), ("C", "O", 2), ("CA", "CB", 1),
    ("CB", "CG", 1), ("CG", "ND1", 1), ("CG", "CD2", 2), ("ND1", "CE1", 2),
    ("CD2", "NE2", 1), ("CE1", "NE2", 1), ("C", "OXT", 1)]
HIS_XYZ = {"N": (-0.53, 1.36, 0.0), "CA": (0.0, 0.0, 0.0),
           "C": (1.52, 0.0, 0.0), "O": (2.15, 1.05, 0.0),
           "CB": (-0.53, -0.75, -1.22), "CG": (-0.20, -2.20, -1.20),
           "ND1": (-0.90, -3.10, -0.45), "CD2": (0.80, -2.85, -1.85),
           "CE1": (-0.35, -4.30, -0.65), "NE2": (0.70, -4.20, -1.45)}
C8M = (-2.30, -2.90, 0.0)          # the 8alpha methyl, ~1.5 A from ND1


def _bonds(bond_list):
    return [{"a1": a, "a2": b, "order": o} for a, b, o in bond_list]


def _neighbours(resname="HIS", resseq=104):
    prev = [pdbio.Atom("ATOM", 0, n, "ALA", "A", resseq - 1, x, y, z, n[:1])
            for n, (x, y, z) in (("CA", (-2.4, 2.95, 0.0)),
                                 ("C", (-1.85, 1.55, 0.0)),
                                 ("O", (-2.6, 0.6, 0.0)))]
    res = [pdbio.Atom("ATOM", 0, n, resname, "A", resseq, *v, n[:1])
           for n, v in HIS_XYZ.items()]
    nxt = [pdbio.Atom("ATOM", 0, n, "ALA", "A", resseq + 1, x, y, z, n[:1])
           for n, (x, y, z) in (("N", (2.2, -1.15, 0.0)),
                                ("CA", (3.65, -1.15, 0.0)))]
    return prev, res, nxt


def _h_of(c, atom):
    return [h for h in c.hydrogens if h["padre"] == atom]


def test_his_apart_via_nd1_shifts_the_tautomer():
    """The HIS CCD entry has the H on NE2 and the ND1=CE1 double bond. With C8M
    as the ND1 substituent the double bond moves to CE1=NE2: neither ND1 nor
    NE2 carries an H and the imidazole is NEUTRAL (like HID, with C8M where HID
    has the H)."""
    pytest.importorskip("rdkit")
    from molechestra.modres_param import SUBSTITUTE_PREFIX, build
    prev, res, nxt = _neighbours()
    c = build(res, prev, nxt, _bonds(CIF_HIS_BONDS), head="N",
                  tail="C", variant=None, label="HIF A:104",
                  substituents=[{"atomo": "ND1", "element": "C",
                                  "x": C8M[0], "y": C8M[1], "z": C8M[2]}])
    assert c.charge == 0
    assert not _h_of(c, "ND1") and not _h_of(c, "NE2")
    assert len(_h_of(c, "CE1")) == 1 and len(_h_of(c, "CD2")) == 1
    order = {(b["a1"], b["a2"]): b["order"] for b in c.bonds}
    assert order[("ND1", "CE1")] == 1 and order[("CE1", "NE2")] == 2
    # the substitute does not stay in the piece
    names = {p["name"] for p in c.heavy}
    assert not any(n.startswith(SUBSTITUTE_PREFIX) for n in names)
    assert not any(b["a1"].startswith(SUBSTITUTE_PREFIX)
                   or b["a2"].startswith(SUBSTITUTE_PREFIX) for b in c.bonds)
    assert not any(h["padre"].startswith(SUBSTITUTE_PREFIX)
                   for h in c.hydrogens)


def test_without_substituent_his_via_nd1_has_no_h_to_remove():
    """Records why the substituent was needed: the F78 route (build and then
    remove 'the' H of the bonded atom) aborts with the His, because in the CCD
    tautomer ND1 has no H."""
    pytest.importorskip("rdkit")
    from molechestra.modres_param import _drop_h, build
    prev, res, nxt = _neighbours()
    c = build(res, prev, nxt, _bonds(CIF_HIS_BONDS), head="N",
                  tail="C", variant=None, label="HIF A:104")
    assert not _h_of(c, "ND1") and len(_h_of(c, "NE2")) == 1
    with pytest.raises(StageError, match="ND1"):
        _drop_h(c, "ND1", "pieza 2")


CYS_XYZ = {"N": (0.0, 1.4, 0.0), "CA": (0.0, 0.0, 0.0), "C": (1.5, 0.0, 0.0),
           "O": (2.1, 1.0, 0.0), "CB": (-0.8, -0.8, 1.0),
           "SG": (-0.6, -2.6, 1.0)}
CYS_BONDS = [("N", "CA", 1), ("CA", "C", 1), ("C", "O", 2), ("CA", "CB", 1),
             ("CB", "SG", 1), ("C", "OXT", 1)]


def test_cys_with_substituent_equals_removing_hg():
    """The verified case (F78) does not change: with C6 as the substituent the
    Cys comes out the same as before, when it was built with HG and HG was
    removed."""
    pytest.importorskip("rdkit")
    from molechestra.modres_param import _drop_h, build
    prev, _, nxt = _neighbours(resseq=166)
    cys = [pdbio.Atom("ATOM", 0, n, "CYS", "A", 166, *v, n[:1])
           for n, v in CYS_XYZ.items()]
    old = build(cys, prev, nxt, _bonds(CYS_BONDS), head="N", tail="C",
                      variant=None, label="CYF")
    _drop_h(old, "SG", "pieza 2")
    new = build(cys, prev, nxt, _bonds(CYS_BONDS), head="N", tail="C",
                      variant=None, label="CYF",
                      substituents=[{"atomo": "SG", "element": "C",
                                      "x": -1.5, "y": -3.6, "z": 2.0}])
    assert new.charge == old.charge == 0
    assert sorted((h["name"], h["padre"]) for h in new.hydrogens) == \
        sorted((h["name"], h["padre"]) for h in old.hydrogens)
    assert sorted(p["name"] for p in new.heavy) == \
        sorted(p["name"] for p in old.heavy)


def test_merge_without_dropping_h_keeps_the_pieces():
    from molechestra.modres_param import Built, merge
    a = Built([{"name": "C8M", "element": "C", "x": 0, "y": 0, "z": 0,
                     "tapa": False}], [],
                   [{"name": "H1", "element": "H", "x": 0, "y": 0, "z": 0,
                     "padre": "C8M", "tapa": False}], -2)
    b = Built([{"name": "ND1", "element": "N", "x": 0, "y": 0, "z": 0,
                     "tapa": False}], [], [], 0)
    c = merge(a, b, "C8M", "ND1", unit_b="HIF", drop_h=False)
    assert [h["name"] for h in c.hydrogens] == ["H1"]
    assert {"a1": "C8M", "a2": "ND1Q", "order": 1} in c.bonds


# --------------------------------------------------------------------------- #
# separate plan with the His apart                                             #
# --------------------------------------------------------------------------- #
def _a(name, resname, resseq, record="ATOM", el=None, chain="A"):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, 0.0, 0.0, 0.0,
                      el or name[:1])


def test_plan_with_the_his_apart():
    from molechestra.s01_separate import _plan_adduct
    his = [_a(n, "HIS", 104) for n in HIS_XYZ]
    cys = [_a(n, "CYS", 166) for n in CYS_XYZ] + [_a("HG", "CYS", 166,
                                                     el="H")]
    fad = [_a(n, "FAD", 600, record="HETATM") for n in ("C6", "C7", "C8M",
                                                        "N5", "C4X")]
    ad = covalent.choose_fusion(_ad(HIS, CYS), "A:166")
    plans, atoms, bonds = _plan_adduct(SimpleNamespace(
        args=SimpleNamespace()), ad, his + cys + fad)
    p1, p2 = plans
    assert [p1["unit"], p2["unit"]] == ["FBC", "HIF"]
    assert p1["covalente"]["enlaces"] == [{"atom_res": "SG", "atom_cof": "C6"}]
    assert p1["quitar_h"] == ["C8M"] and p2["quitar_h"] == ["ND1"]
    assert p2["pareja"]["atom"] == "C8M"
    assert {a.resname for a in atoms[("A", 104, "")]} == {"HIF"}
    assert bonds[0]["a"]["atom"] == "C8M" and bonds[0]["b"]["atom"] == "ND1"


def test_docking_his_apart_has_no_h_on_the_n(tmp_path):
    """The docking receptor: the separate His carries no H on either imidazole
    N (ND1 is bonded to C8M and NE2 stays pyridine-like)."""
    pytest.importorskip("rdkit")
    from molechestra.modres_param import docking_hydrogens
    cif = tmp_path / "x.cif"
    cif.write_text(
        "data_X\nloop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
        "_chem_comp_bond.pdbx_aromatic_flag\n" +
        "".join(f"HIS {a} {b} {'DOUB' if o == 2 else 'SING'} N\n"
                for a, b, o in CIF_HIS_BONDS))
    prev, res, nxt = _neighbours(resname="HIF")
    fbc = [pdbio.Atom("ATOM", 0, "C8M", "FBC", "A", 166, *C8M, "C")]
    plan = {"chain": "A", "resseq": 104, "icode": "", "codigo": "HIS",
            "cabeza": "N", "cola": "C", "quitar_h": ["ND1"],
            "pareja": {"unidad": "FBC", "chain": "A", "resseq": 166,
                       "atom": "C8M"}}
    ctx = SimpleNamespace(args=SimpleNamespace(structure=str(cif)))
    hs = docking_hydrogens(ctx, prev + res + nxt + fbc, [plan])[("A", 104, "")]
    assert len(hs) == 6               # H, HA, 2 on CB, the one on CD2 and the one on CE1

    def near(h, n):
        x, y, z = HIS_XYZ[n]
        return ((h.x - x) ** 2 + (h.y - y) ** 2 + (h.z - z) ** 2) ** 0.5 < 1.2
    assert not [h for h in hs if near(h, "ND1") or near(h, "NE2")]


# --------------------------------------------------------------------------- #
# F126: the aromatic C improper at every crossing                              #
# --------------------------------------------------------------------------- #
def test_crossings_include_the_fused_bond():
    from molechestra.modres_param import plan_crossings
    plan = {"covalente": {"enlaces": [{"atom_res": "SG", "atom_cof": "C6"}]}}
    assert plan_crossings(plan, {"atomo_a": "C8M", "atomo": "ND1Q"}) == \
        [("C6", "SG"), ("C8M", "ND1Q")]
    assert plan_crossings({}, None) == []


def _mol2(path, types):
    from molechestra import mol2io
    mol2io.write(path, [{"id": i, "name": n, "x": 0.0, "y": 0.0, "z": 0.0,
                            "type": t, "charge": 0.0}
                           for i, (n, t) in enumerate(types.items())], [],
                    "FBC")


@pytest.mark.parametrize("line,old", [
    ("ca-ca-ca-ss        10.5          180.0         2.0          Same as "
     "X -X -cc-X , penalty score= 41.9 (use general term))", True),
    ("ca-ca-ca-ss          1.1            180.0           2.0          Same "
     "as ca-ca-ca-c3 in gaff2.dat (aromatic substituent; molechestra F78, was "
     "10.5 by analogy)", False)])
def test_reused_entry_with_the_generic_improper_warns(tmp_path, line,
                                                         old):
    """A monocovalent 6-S-cysteinyl (or the fused Cys of a bicovalent adduct)
    stored before F126 has the generic improper: reusing it warns and says
    how to recompute it."""
    from molechestra.modres_param import uncorrected_impropers
    dest = {s: tmp_path / f"FC6{s}" for s in (".mol2", ".frcmod", ".lib")}
    _mol2(dest[".mol2"], {"C6": "ca", "SG": "ss", "C8M": "c3"})
    dest[".frcmod"].write_text(f"IMPROPER\n{line}\n\nNONBON\n")
    plan = {"covalente": {"enlaces": [{"atom_res": "SG", "atom_cof": "C6"}]}}
    assert uncorrected_impropers(plan, dest, None) == \
        (["ca-ca-ca-ss"] if old else [])


# --------------------------------------------------------------------------- #
# methods                                                                      #
# --------------------------------------------------------------------------- #
def _methods(info, residues, spanish=True, **extra_ad):
    from molechestra import methods
    d = SimpleNamespace(
        meta={"modres_params": [info]},
        extra=lambda stage, key: ([{"resname": "FBC", "cof_resname": "FAD",
                                      "cof_num": 600, "bicovalente": True,
                                      "residuos": residues, **extra_ad}]
                                    if key == "covalent_adducts" else None))
    P = []
    methods._covalent_methods(d, P, lambda c: None, spanish)
    return " ".join(P)


def test_methods_with_the_his_apart_says_hid_and_the_c6_improper():
    txt = _methods({"unidad": "FBC", "segundo": {"padre": "HID",
                                                  "enlace": "C8M-ND1"},
                    "impropios_aromaticos": ["C6-SG: ..."]},
                   [CYS, HIS])
    assert "como HID" in txt and "CYX" not in txt
    assert "(C6)" in txt


def test_methods_without_aromatic_c_does_not_invent_the_improper():
    txt = _methods({"unidad": "FBC", "segundo": {"padre": "HID",
                                                  "enlace": "C8M-ND1"},
                    "impropios_aromaticos": []}, [CYS, HIS])
    assert "impropio" not in txt


def test_methods_old_meta_keeps_the_f78_sentence():
    txt = _methods({"unidad": "FBC", "segundo": {"padre": "CYX",
                                                  "enlace": "C6-SG"}},
                   [HIS, CYS])
    assert "como CYX" in txt and "(C6)" in txt


# --------------------------------------------------------------------------- #
# F125 review: the non-default partition is flagged                           #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec,warns", [("A:166", True), ("A:104", False),
                                        (None, False)])
def test_covalent_fuse_warns_only_if_the_partition_changes(caplog, spec, warns):
    import logging
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        covalent.choose_fusion(_ad(HIS, CYS), spec)
    assert ("F125" in caplog.text and "DEPEND on the partition"
            in caplog.text) is warns


def test_default_partition():
    assert covalent.default_partition(_ad(HIS, CYS))
    assert not covalent.default_partition(_ad(CYS, HIS))


INFO_FUSE = {"unidad": "FBC", "segundo": {"padre": "HID", "enlace": "C8M-ND1"},
             "impropios_aromaticos": []}
INFO_STD = {"unidad": "FBC", "segundo": {"padre": "CYX", "enlace": "C6-SG"},
            "impropios_aromaticos": ["C6-SG: ..."]}


@pytest.mark.parametrize("spanish,phrase", [(True, "NO es la por defecto"),
                                      (False, "NOT molechestra's default")])
def test_methods_declares_the_partition_only_with_fuse(spanish, phrase):
    fused = _methods(INFO_FUSE, [CYS, HIS], spanish=spanish,
                     particion_por_defecto=False)
    assert phrase in fused and "F125" in fused and "C8M-ND1" in fused
    std = _methods(INFO_STD, [HIS, CYS], spanish=spanish,
                   particion_por_defecto=True)
    assert phrase not in std and "F125" not in std
    # old state without the key: it is inferred from the residue order
    assert phrase in _methods(INFO_FUSE, [CYS, HIS], spanish=spanish)
    assert phrase not in _methods(INFO_STD, [HIS, CYS], spanish=spanish)
