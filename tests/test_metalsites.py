"""Bonded metal sites (metalsites.py) and the published/metal packages.

Also verified on the GPU station (RTX 5080) against real structures (ANALISIS.md): 2FDN
(2 x Fe4S4), 2GIV (ZAFF centre 3, IDENTICAL to the prmtop of the official tutorial
except for the carboxylate LJ, which the tutorial overrides) and 3KS3 (ZAFF centre 7).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import metalsites as ms
from molechestra import pdbio
from molechestra.errors import StageError

METAL = ms.METAL_DIR


def _at(record, name, resname, chain, resseq, x, y, z, el=None):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, x, y, z,
                      el or name[:1])


# --------------------------------------------------------------------------- #
# Packages: the corrections must be ONLY the documented ones                   #
# --------------------------------------------------------------------------- #
def _prep_charges(path: Path) -> dict[str, dict[str, float]]:
    out, unit = {}, None
    for l in path.read_text().splitlines():
        m = re.match(r"^\s*([A-Z0-9]{3})\s+INT\s", l)
        if m:
            unit = m.group(1)
            out[unit] = {}
            continue
        p = l.split()
        if unit and len(p) >= 11 and p[0].isdigit() and p[1] != "DUMM":
            out[unit][p[1]] = float(p[-1])
    return out


def test_fe4s4_only_the_C_and_O_charges_are_swapped():
    fe = METAL / "fe4s4-swart"
    total = sum(_prep_charges(fe / "SF4.prepi")["SF4"].values())
    for u in "ABCD":
        orig = _prep_charges(fe / "original" / f"CY{u}.in")[f"CY{u}"]
        corr = _prep_charges(fe / f"CY{u}.in")[f"CY{u}"]
        assert orig["C"] < 0 < orig["O"]                 # the published error
        assert corr["C"] == orig["O"] and corr["O"] == orig["C"]
        assert {k: v for k, v in corr.items() if k not in ("C", "O")} == \
               {k: v for k, v in orig.items() if k not in ("C", "O")}
        total += sum(corr.values())
    assert abs(total - (-2.0)) < 1e-3                    # [Fe4S4(SCys)4]2-


#: parm10.dat types (ff14SB)
FF14SB = {"C", "CA", "CB", "CC", "CD", "CI", "CK", "CP", "CM", "CS", "CN", "CQ", "CR", "CT", "CV", "CW", "C*", "CX", "CY", "CZ", "C5", "C4", "C0", "H", "HC", "H1", "H2", "H3", "HA", "H4", "H5", "HO", "HS", "HP", "HZ", "F", "Cl", "Br", "I", "MG", "N", "NA", "NB", "NC", "N2", "N3", "NT", "N*", "NY", "O", "O2", "OH", "OS", "OP", "P", "S", "SH", "CU", "FE", "HW", "OW", "X"}


def _terms(frcmod: Path):
    sec = None
    for l in frcmod.read_text().splitlines():
        s = l.strip()
        head = s.split()[0] if s else ""
        if head in ("MASS", "BOND", "ANGL", "ANGLE", "DIHE", "IMPR", "NONB",
                   "NONBON"):
            sec = head
            continue
        if not s or sec is None:
            continue
        if sec in ("MASS", "NONB", "NONBON"):
            yield sec, [l[:2].strip()]
        else:
            m = re.match(r"^((?:[A-Za-z0-9* ]{2}-){1,3}[A-Za-z0-9* ]{2})", l)
            if m:
                yield sec, [t.strip() for t in m.group(1).split("-")]


@pytest.mark.parametrize("frcmod", ["zaff/ZAFF.frcmod"])
def test_zaff_overrides_no_ff14SB_term(frcmod):
    """The original ZAFF.frcmod redefines NONB for O2/N2/N3/NT/NY: with it, ALL
    the protein carboxylates ended up with LJ 1.77/0.152 instead of
    1.6612/0.21 (the value in the tutorial's own prmtop)."""
    bad = [(s, t) for s, t in _terms(METAL / frcmod)
             if all(x in FF14SB for x in t)]
    assert bad == []
    bad_orig = [(s, t) for s, t in _terms(METAL / "zaff/original/ZAFF.frcmod")
                  if s == "NONB" and all(x in FF14SB for x in t)]
    assert ("NONB", ["O2"]) in bad_orig                # the defect that was there


def test_zaff_each_centre_sums_to_an_integer_charge():
    q = {u: sum(c.values()) for u, c in
         _prep_charges(METAL / "zaff" / "ZAFF.prep").items()}
    centres = list(ms.ZAFF_CENTRES.items()) + [
        (ms.WATER_COMPOSITION, v) for v in ms.ZAFF_WATER_CENTRES.values()]
    for comp, (cid, zn, units) in centres:
        total = q[zn] + sum(q[u] for us in units.values() for u in us)
        assert abs(total - round(total)) < 5e-3, (cid, total)
        assert sum(len(us) for us in units.values()) == 4


def test_tleap_lines_point_to_existing_files(tmp_path):
    staged = []
    lines = ms.tleap_lines(
        [{"paquete": "zaff"}, {"paquete": "fe4s4-swart"}, {"paquete": "zaff"}],
        lambda f: staged.append(Path(f)) or Path(f).name)
    assert all(f.exists() for f in staged)
    assert sum(l.startswith("addAtomTypes") for l in lines) == 2   # no repeats
    assert "loadamberparams ZAFF.frcmod" in lines


# --------------------------------------------------------------------------- #
# Fe4S4                                                                        #
# --------------------------------------------------------------------------- #
def _cubane(fe_labels):
    """Ideal cubane: Fe on 4 alternate vertices, S on the other 4. The
    Fe-S distances are fitted to the model r0 for the given numbering."""
    v = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    fes = [_at("HETATM", n, "SF4", "A", 61, *(1.2 * c for c in p), el="FE")
           for n, p in zip(fe_labels, v)]
    ss = [_at("HETATM", f"S{i}", "SF4", "A", 61, *(-1.35 * c for c in p),
              el="S") for i, p in enumerate(v, 1)]
    return fes, ss


def test_fe4s4_each_S_is_named_after_the_opposite_Fe():
    fes, ss = _cubane(["FE1", "FE2", "FE3", "FE4"])
    fe_names, s_names, _rmsd = ms.name_fe4s4(fes, ss)
    for s in ss:
        farthest = max(fes, key=lambda f: math.dist((f.x, f.y, f.z),
                                                 (s.x, s.y, s.z)))
        assert s_names[id(s)] == ms.S_OPPOSITE[fe_names[id(farthest)]]
    assert sorted(fe_names.values()) == ["FE1", "FE2", "FE3", "FE4"]
    assert sorted(s_names.values()) == ["SK", "SL", "SM", "SN"]


def test_fe4s4_picks_the_numbering_that_reproduces_the_distances():
    """The crystal is built WITH the model distances for a known
    numbering; name_fe4s4 has to recover it (rmsd ~0)."""
    fes, ss = _cubane(["a", "b", "c", "d"])
    truth = dict(zip(["a", "b", "c", "d"], ["FE3", "FE1", "FE4", "FE2"]))
    # move the S atoms so each Fe-S has its r0
    import numpy as np
    for _ in range(300):
        for s in ss:
            farthest = max(fes, key=lambda f: math.dist((f.x, f.y, f.z),
                                                     (s.x, s.y, s.z)))
            s_name = ms.S_OPPOSITE[truth[farthest.name]]
            for f in fes:
                if f is farthest:
                    continue
                r0 = ms.R0_FES[(ms.FE_TYPE[truth[f.name]], ms.S_TYPE[s_name])]
                d = np.array([s.x - f.x, s.y - f.y, s.z - f.z])
                n = np.linalg.norm(d)
                s.x, s.y, s.z = (np.array([f.x, f.y, f.z])
                                 + d / n * (n + 0.3 * (r0 - n)))
    fe_names, _, rmsd = ms.name_fe4s4(fes, ss)
    assert rmsd < 0.02
    # the cubane is symmetric: the chosen numbering reproduces the distances
    # as well as the true one
    assert {fe_names[id(f)] for f in fes} == set(truth.values())


# --------------------------------------------------------------------------- #
# ZAFF                                                                         #
# --------------------------------------------------------------------------- #
def _zn_site(ligs, zn=(0.0, 0.0, 0.0)):
    """ligs: [(resname, atom, resseq, direction, distance)]"""
    ats = [_at("HETATM", "ZN", "ZN", "A", 500, *zn, el="ZN")]
    for rn, name, rs, (dx, dy, dz), d in ligs:
        n = math.sqrt(dx * dx + dy * dy + dz * dz)
        rec = "HETATM" if rn == "HOH" else "ATOM"
        ats.append(_at(rec, name, rn, "A", rs, dx / n * d, dy / n * d,
                       dz / n * d, el=name[0]))
    return ats


TETRA = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def test_zaff_cys4_is_centre_1():
    ats = _zn_site([("CYS", "SG", 10 + i, TETRA[i], 2.33) for i in range(4)])
    sites, warnings = ms.detect(ats, keep_ions=False, zn_water=None)
    assert warnings == [] and len(sites) == 1
    s = sites[0]
    assert s.residues[0]["resname"] == "ZN1" and s.charge == -2
    assert {l["unidad"] for l in s.ligands} == {"CY1"}


def test_zaff_his_via_NE2_is_HID_and_via_ND1_is_HIE():
    ats = _zn_site([("CYS", "SG", 1, TETRA[0], 2.3),
                     ("CYS", "SG", 2, TETRA[1], 2.3),
                     ("CYS", "SG", 3, TETRA[2], 2.3),
                     ("HIS", "NE2", 4, TETRA[3], 2.1)])
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None)
    assert s.residues[0]["resname"] == "ZN3"
    his = next(l for l in s.ligands if l["clase"] == "HD")
    assert his["unidad"] == "HD1" and his["atom"] == "NE2"
    ats[-1].name = "ND1"
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None)
    assert s.residues[0]["resname"] == "ZN2"


def test_zaff_three_his_and_water_requires_choosing_the_water():
    ligs = [("HIS", "NE2", 94, TETRA[0], 2.03), ("HIS", "NE2", 96, TETRA[1], 2.04),
            ("HIS", "ND1", 119, TETRA[2], 2.02), ("HOH", "O", 402, TETRA[3], 1.9)]
    with pytest.raises(StageError) as e:
        ms.detect(_zn_site(ligs), keep_ions=False, zn_water=None)
    assert "--zn-water" in str(e.value)
    (s,), _ = ms.detect(_zn_site(ligs), keep_ions=False, zn_water="oh")
    units = [l["unidad"] for l in s.ligands]
    assert s.residues[0]["resname"] == "ZN7" and "OH1" in units
    # sequence order: the first HID is HD6
    hd = [(l["resseq"], l["unidad"]) for l in s.ligands if l["clase"] == "HD"]
    assert sorted(hd) == [(94, "HD6"), (96, "HD7")]
    assert s.residues[1]["resname"] == "OH1"               # the water joins the site


def test_zaff_weak_water_at_2_57_does_not_count():
    """3KS3: a water at 2.57 A made the Zn five-coordinate with the single
    2.7 A cutoff; it is a second-shell contact."""
    ligs = [("HIS", "NE2", 94, TETRA[0], 2.03), ("HIS", "NE2", 96, TETRA[1], 2.04),
            ("HIS", "ND1", 119, TETRA[2], 2.02), ("HOH", "O", 402, TETRA[3], 1.9),
            ("HOH", "O", 707, (0, 0, 1), 2.57)]
    (s,), _ = ms.detect(_zn_site(ligs), keep_ions=False, zn_water="h2o")
    assert s.residues[0]["resname"] == "ZN6"


def test_zaff_not_applicable_returns_the_reason():
    # three-coordinate
    ats = _zn_site([("CYS", "SG", 1 + i, TETRA[i], 2.3) for i in range(3)])
    sites, warnings = ms.detect(ats, keep_ions=False, zn_water=None)
    assert sites == [] and "four-coordinate" in warnings[0]
    # bidentate Asp
    ats = _zn_site([("CYS", "SG", 1, TETRA[0], 2.3), ("CYS", "SG", 2, TETRA[1], 2.3),
                     ("HIS", "NE2", 3, TETRA[2], 2.1),
                     ("ASP", "OD1", 4, TETRA[3], 2.1),
                     ("ASP", "OD2", 4, (-1, -1, 0.5), 2.2)])
    sites, warnings = ms.detect(ats, keep_ions=False, zn_water=None)
    assert sites == [] and "bidentate" in warnings[0]


def test_with_keep_ions_the_zn_stays_non_bonded():
    ats = _zn_site([("CYS", "SG", 10 + i, TETRA[i], 2.33) for i in range(4)])
    assert ms.detect(ats, keep_ions=True, zn_water=None) == ([], [])


def test_site_with_ligand_in_dropped_chain_is_not_built():
    ats = _zn_site([("CYS", "SG", 10 + i, TETRA[i], 2.33) for i in range(4)])
    sites, warnings = ms.detect(ats, keep_ions=False, zn_water=None,
                                 chains={"B"})
    assert sites == [] and "--chains" in warnings[0]


def test_site_bonds_and_renames():
    ats = _zn_site([("CYS", "SG", 10 + i, TETRA[i], 2.33) for i in range(4)])
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None)
    d = [s.to_dict()]
    renames = ms.protein_renames(d)
    assert set(renames) == {("A", 10), ("A", 11), ("A", 12), ("A", 13)}
    bonds = ms.bonds_of(d)
    assert len(bonds) == 4
    assert bonds[0]["a"] == {"chain": "M", "resseq": 9001, "icode": "",
                          "resname": "ZN1", "atom": "ZN"}
    assert bonds[0]["b"]["resname"] == "CY1" and bonds[0]["b"]["atom"] == "SG"


# --------------------------------------------------------------------------- #
# F58: the crystal water displaced by the ligand is left out                  #
# --------------------------------------------------------------------------- #
def test_assemble_removes_the_water_the_ligand_displaced(tmp_path):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s08_assemble import assemble
    from molechestra.state import State
    work = tmp_path / "w"
    work.mkdir()
    args = SimpleNamespace(no_cofactor=True, cofactor_resname=None,
                           cofactor_map=None, resname="LIG", n_lig_copies=1,
                           allow_clashes=True)
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    pdbio.write_pdb(ctx.paths.protein_amber,
                    [_at("ATOM", "CA", "ALA", "A", 1, 20.0, 0, 0)])
    pdbio.write_pdb(ctx.paths.lig_pose,
                    [_at("HETATM", "C1", "LIG", "L", 1, 0, 0, 0),
                     _at("HETATM", "O1", "LIG", "L", 1, 1.4, 0, 0)])
    ctx.paths.waters_pdb.write_text(
        pdbio.format_atom(_at("ATOM", "O", "WAT", "W", 1, 1.4, 0.6, 0),
                          serial=1) + "\nTER\n"
        + pdbio.format_atom(_at("ATOM", "O", "WAT", "W", 2, 4.2, 0, 0),
                            serial=2) + "\nTER\nEND\n", encoding="utf-8")
    assemble(ctx)
    wat = [a for a in pdbio.iter_atoms(ctx.paths.complex_pdb)
           if a.resname == "WAT"]
    assert len(wat) == 1 and abs(wat[0].x - 4.2) < 1e-3


def test_zaff_the_HID_hbonded_to_the_HIE_goes_first():
    """Centres 6/7: the first HID (HD4/HD6) is the one that hydrogen-bonds via the
    backbone to the site HIE (ZAFF criterion; in 3KS3 His94, at
    2.83 A from His119). Here it is the SECOND in sequence: the order changes."""
    ligs = [("HIS", "NE2", 94, TETRA[0], 2.03), ("HIS", "NE2", 96, TETRA[1], 2.04),
            ("HIS", "ND1", 119, TETRA[2], 2.02), ("HOH", "O", 402, TETRA[3], 1.9)]
    ats = _zn_site(ligs)
    # backbone: the O of 96 at 2.9 A from the ND1/NE2 of 119; that of 94 far away
    nd1_119 = next(a for a in ats if a.resseq == 119)
    u = [v / 2.02 for v in (nd1_119.x, nd1_119.y, nd1_119.z)]   # away from the Zn
    ats.append(_at("ATOM", "O", "HIS", "A", 96, *(c + 2.9 * k for c, k in
                                                   zip((nd1_119.x, nd1_119.y,
                                                        nd1_119.z), u))))
    ats.append(_at("ATOM", "O", "HIS", "A", 94, 20.0, 20.0, 20.0))
    (s,), _ = ms.detect(ats, keep_ions=False, zn_water="oh")
    hd = {l["resseq"]: l["unidad"] for l in s.ligands if l["clase"] == "HD"}
    assert hd == {96: "HD6", 94: "HD7"}


def test_validate_tolerates_long_metal_ligand_bonds(monkeypatch, tmp_path):
    """Ca-O 2.4-2.7 / MCPB builds up to 2.8 A: with the single 2.5 A limit of
    F47 correct sites were rejected. A C-N at 2.7 A is still impossible."""
    import sys
    import types

    from molechestra import s10_validate as v

    class _R:
        def __init__(self, n):
            self.name, self.number, self.idx = n, 0, 0

    class _A:
        def __init__(self, name, z):
            self.name, self.atomic_number, self.residue = name, z, _R("X")

    class _B:
        def __init__(self, a1, a2, d):
            self.atom1, self.atom2, self._d = a1, a2, d

        def measure(self):
            return self._d

    st = types.SimpleNamespace(bonds=[_B(_A("ZN", 30), _A("O", 8), 2.7),
                                      _B(_A("C", 6), _A("N", 7), 2.7)])
    monkeypatch.setitem(sys.modules, "parmed",
                        types.SimpleNamespace(load_file=lambda *a, **k: st))
    bad = v._stretched_bonds(tmp_path / "x", tmp_path / "y")
    assert [(m["a"], m["b"]) for m in bad] == [("X1@C", "X1@N")]


def _loop_blocks(path: Path) -> dict[str, list[tuple[str, str]]]:
    """{unit: [(a, b) of its LOOP section]} of a .prep."""
    out, unit, in_loop = {}, None, False
    for l in path.read_text().splitlines():
        m = re.match(r"^\s*([A-Z0-9]{3})\s+INT\s", l)
        if m:
            unit, in_loop = m.group(1), False
            out[unit] = []
            continue
        s = l.split()
        if s == ["LOOP"]:
            in_loop = True
        elif not s or s[0] in ("IMPROPER", "DONE"):
            in_loop = False
        elif in_loop and unit and len(s) == 2:
            out[unit].append((s[0], s[1]))
    return out


def test_zaff_waters_lack_the_tip3p_H_H_bond_f180():
    """F180: ZAFF's WT1 (and WT2/WT3) carry 'LOOP H1 H2', which tleap turns into a
    1.5136 A HW-HW bond (the TIP3P one). Since the residue is not named WAT,
    pmemd does not treat it as rigid water and pmemd.cuda's SHAKEH aborts ('Hydrogen
    atom ... appears to have multiple bonds', heat of s_1CA2_zn_zaff on the lab server).
    Without the LOOP, SHAKE constrains both O-H and the H-O-H angle comes from the
    HW-O1-HW term that ZAFF.frcmod already carries (100 kcal/mol/rad2, 104.52; the
    HW-OW-HW "TIP3P water" of parm98.dat/parm99EP.dat)."""
    orig = _loop_blocks(METAL / "zaff" / "original" / "ZAFF.prep")
    corr = _loop_blocks(METAL / "zaff" / "ZAFF.prep")
    waters = ("WT1", "WT2", "WT3")
    for u in waters:
        assert orig[u] == [("H1", "H2")]                 # the defect that was there
        assert corr[u] == []
    # the remaining LOOPs (His rings) stay as they were
    assert {u: v for u, v in corr.items() if u not in waters} == \
           {u: v for u, v in orig.items() if u not in waters}
    fr = (METAL / "zaff" / "ZAFF.frcmod").read_text()
    for o in ("O1", "O3", "O4"):
        assert re.search(rf"^HW-{o}-HW\s+100\.000\s+104\.520", fr, re.M), o
