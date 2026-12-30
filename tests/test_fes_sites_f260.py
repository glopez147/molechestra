"""F260/F261: Fe2S2 (FES) and Fe3S4 (F3S) clusters built BONDED.

The packages are derived with MCPB.py + Psi4 (tools/fes_mcpb/); these tests
use a fake package in tmp_path so that they check the detection, the
numbering and the messages without depending on the harvest of the QM.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import metalsites as ms
from molechestra import pdbio
from molechestra.errors import StageError

FE1, FE2 = (0.0, 0.0, 1.35), (0.0, 0.0, -1.35)
S1, S2 = (1.75, 0.0, 0.0), (-1.75, 0.0, 0.0)
SG_XYZ = [(0, 1.9, 2.6), (0, -1.9, 2.6), (0, 1.9, -2.6), (0, -1.9, -2.6)]


def _at(record, name, resname, chain, resseq, xyz, el):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, *xyz, el)


def _system(cluster_names=("FE1", "FE2", "S1", "S2"),
            resseqs=(10, 15, 40, 50)):
    """An Fe2S2 in the PDB convention + 4 Cys (two per Fe; the SG in
    SG_XYZ order get `resseqs`)."""
    het = [_at("HETATM", n, "FES", "A", 200, xyz, n[:2] if n.startswith("FE")
               else "S")
           for n, xyz in zip(cluster_names, (FE1, FE2, S1, S2))]
    prot = [_at("ATOM", "SG", "CYS", "A", r, xyz, "S")
            for r, xyz in zip(resseqs, SG_XYZ)]
    return het + prot


def _mol2(path, unit, charges, atoms=None):
    """`atoms`: [(name, xyz)] (the coordinates of the derivation crystal,
    which F300 reads); without them X1, X2... at the origin."""
    atoms = atoms or [(f"X{i}", (0.0, 0.0, 0.0))
                      for i in range(1, len(charges) + 1)]
    lines = ["@<TRIPOS>MOLECULE", unit, "", "@<TRIPOS>ATOM"]
    for i, ((n, xyz), q) in enumerate(zip(atoms, charges), 1):
        lines.append(f"{i} {n} {xyz[0]} {xyz[1]} {xyz[2]} C 1 {unit} {q}")
    lines.append("@<TRIPOS>BOND")
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture(params=["ox"])
def fake_package(request, tmp_path, monkeypatch):
    state = request.param
    name = ms.FES_PACKAGES[("FES", state)]
    d = tmp_path / name
    d.mkdir()
    # the "derivation crystal" of the fake package is _system() itself
    _mol2(d / "FSO.mol2", "FSO", [0.5, 0.5, -0.75, -0.75],
          list(zip(("FE1", "FE2", "S1", "S2"), (FE1, FE2, S1, S2))))
    for i in range(1, 5):
        _mol2(d / f"CJ{i}.mol2", f"CJ{i}", [-0.375], [("SG", SG_XYZ[i - 1])])
    site = {"cluster": "FES", "state": state, "unit": "FSO", "charge": -2.0,
            "mol2": [["FSO", "FSO.mol2"]] + [[f"CJ{i}", f"CJ{i}.mol2"]
                                             for i in range(1, 5)],
            "aminoacidos": [f"CJ{i}" for i in range(1, 5)],
            "frcmod": ["FSO.frcmod"], "tipos": [["Q1", "Fe", "sp3"]],
            "fe_s_r0": {"FE1-S1": 2.20, "FE1-S2": 2.22, "FE2-S1": 2.24,
                        "FE2-S2": 2.26},
            "cys": [{"unit": "CJ1", "fe": "FE1", "r0": 2.30, "resseq": 10},
                    {"unit": "CJ2", "fe": "FE1", "r0": 2.31, "resseq": 15},
                    {"unit": "CJ3", "fe": "FE2", "r0": 2.32, "resseq": 40},
                    {"unit": "CJ4", "fe": "FE2", "r0": 2.33, "resseq": 50}],
            "derivacion": {"pdb": "FAKE.pdb", "chain": "A"},
            "cita": "test"}
    (d / "site.json").write_text(json.dumps(site))
    monkeypatch.setattr(ms, "METAL_DIR", tmp_path)
    monkeypatch.setattr(ms, "PACKAGES", dict(ms.PACKAGES))
    ms._register_fes_packages()
    return name


def test_without_state_it_asks_for_it():
    with pytest.raises(StageError, match="--fes-state"):
        ms.detect(_system(), keep_ions=False, zn_water=None)


def test_without_state_and_ignore_het_it_warns():
    sites, warns = ms.detect(_system(), keep_ions=False, zn_water=None,
                             ignore_het=True)
    assert sites == [] and any("--fes-state" in w for w in warns)


def test_state_without_package_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(ms, "PACKAGES", {k: v for k, v in ms.PACKAGES.items()
                                         if k not in ms.FES_PACKAGES.values()})
    with pytest.raises(StageError, match="not been harvested"):
        ms.detect(_system(), keep_ions=False, zn_water=None, fes_state="red")


def test_site_with_fake_package(fake_package):
    sites, warns = ms.detect(_system(), keep_ions=False, zn_water=None,
                             fes_state="ox")
    assert not warns
    (s,) = sites
    assert s.package == fake_package
    assert s.charge == -2
    assert [r["resname"] for r in s.residues] == ["FSO"]
    assert sorted(a["name"] for a in s.residues[0]["atoms"]) == \
        ["FE1", "FE2", "S1", "S2"]
    units = {(lig["resseq"], lig["unidad"], lig["metal_atom"])
             for lig in s.ligands}
    # two Cys per Fe, in sequence order -> the units of the model
    assert units == {(10, "CJ1", "FE1"), (15, "CJ2", "FE1"),
                     (40, "CJ3", "FE2"), (50, "CJ4", "FE2")}
    bonds = ms.bonds_of([s.to_dict()])
    assert len(bonds) == 4 and all(b["b"]["atom"] == "SG" for b in bonds)


def test_numbering_follows_the_cys_not_the_crystal_names(fake_package):
    """F300: the Fe of the package go to the crystal Fe bound to the Cys at
    the same positions in sequence as in the derivation, whatever the crystal
    calls them (here the PDB names of the two Fe and two S are swapped)."""
    sites, _ = ms.detect(_system(("FE2", "FE1", "S2", "S1")), keep_ions=False,
                         zn_water=None, fes_state="ox")
    (s,) = sites
    by_name = {a["name"]: (a["x"], a["y"], a["z"]) for a in
               s.residues[0]["atoms"]}
    assert by_name == {"FE1": FE1, "FE2": FE2, "S1": S1, "S2": S2}


def test_numbering_rejects_a_broken_cluster(fake_package):
    atoms = [a for a in _system() if a.name != "FE2"] + \
        [_at("HETATM", "FE2", "FES", "A", 200, (0, 0, -6.0), "FE")]
    with pytest.raises(StageError, match="reproduces"):
        ms.detect(atoms, keep_ions=False, zn_water=None, fes_state="ox")


def test_cluster_with_wrong_cys_count_is_a_warning(fake_package):
    atoms = [a for a in _system() if a.resseq != 50]
    sites, warns = ms.detect(atoms, keep_ions=False, zn_water=None,
                             fes_state="ox")
    assert sites == [] and any("4 Cys" in w for w in warns)


def test_fes_state_in_cli_and_state():
    from molechestra import state
    from molechestra.cli import build_parser
    assert "fes_state" in state.STAGE_ARGS["separate"]
    a = build_parser().parse_args(["separate", "--structure", "x.pdb", "-o", "w",
                                   "--fes-state", "red"])
    assert a.fes_state == "red"


def test_f261_hints_do_not_claim_a_complete_published_set():
    from molechestra import s01_separate as sep
    for rn in ("FES", "F3S"):
        hint = sep.CLUSTER_HINTS[rn]
        assert "ARE published" not in hint
        assert "--fes-state" in hint
        assert "angles" in hint and "LJ" in hint


def test_geometry_of_the_fixture():
    assert math.dist(FE1, S1) == pytest.approx(2.2, abs=0.02)


def test_separate_passes_the_flag(monkeypatch):
    """s01_separate hands --fes-state to metalsites.detect."""
    from molechestra import s01_separate as sep
    seen = {}

    def fake_detect(*_a, **kw):
        seen.update(kw)
        return [], []
    monkeypatch.setattr(sep.metalsites, "detect", fake_detect)
    monkeypatch.setattr(sep.metalsites, "save", lambda *a, **k: None)
    ctx = SimpleNamespace(args=SimpleNamespace(fes_state="ox"),
                          paths=SimpleNamespace(metal_sites_json=None))
    sep._metal_sites(ctx, [])
    assert seen["fes_state"] == "ox"


@pytest.mark.parametrize("fake_package", ["red"], indirect=True)
def test_reduced_warns_which_fe_took_the_electron(fake_package, caplog):
    """Scientific review of F260: in [Fe2S2]+ the Fe(II) is assigned by
    geometry, which does not show the valence: the log has to say which."""
    caplog.set_level("WARNING", logger="molechestra")
    sites, _ = ms.detect(_system(), keep_ions=False, zn_water=None,
                         fes_state="red")
    assert sites
    assert any("flipped Fe of the model (FE1" in r.message
               for r in caplog.records)


def test_make_package_renames_only_the_key_of_frcmod_lines():
    """tools/fes_mcpb/make_package.py: the MCPB types (M1, Y1...) are renamed
    in the key columns; numbers and comments stay byte for byte."""
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "tools/fes_mcpb/make_package.py"
    spec = importlib.util.spec_from_file_location("make_package", p)
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    text = ("Remark line\nMASS\nM1 55.85  0.000  ! Fe\n\nBOND\n"
            "M1-Y1  100.0  2.250  Created by Seminario\n"
            "Y2-M1   80.0  2.310\n\nANGL\nY1-M1-Y2   20.00  110.00\n\n"
            "DIHE\nX -M1-Y1-X    3    0.00    0.0   3.0\n\n"
            "NONB\nM1  1.4130  0.0130\n")
    out = mp.rename_frcmod(text, {"M1": "J1", "Y1": "J4", "Y2": "Ja"})
    assert "J1-J4  100.0  2.250  Created by Seminario" in out
    assert "Ja-J1   80.0  2.310" in out
    assert "J4-J1-Ja   20.00  110.00" in out
    assert "X -J1-J4-X    3    0.00    0.0   3.0" in out
    assert "J1  1.4130  0.0130" in out and "J1 55.85" in out
    assert out.splitlines()[0] == "Remark line"
    # one name per (cluster, state), none repeated
    assert len({v for v in mp.NAMES.values()}) == 4


def _make_package_module():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "tools/fes_mcpb/make_package.py"
    spec = importlib.util.spec_from_file_location("make_package", p)
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    return mp


def test_f298_make_package_renames_indented_nonb_lines():
    """F298: MCPB.py writes the NONB lines with two leading spaces (the
    (2X,A2,...) format of parm.dat); the renamer took the first two columns as
    the key, renamed nothing there and tleap found no LJ for J1...J5/Ja...Jd
    (e2e 1A70 ox, Errors = 8). Lines copied from the real FSO frcmod."""
    mp = _make_package_module()
    text = ("REMARK GOES HERE, THIS FILE IS GENERATED BY MCPB.PY\nMASS\n"
            "M1 55.85                              Fe ion\n \nNONB\n"
            "  M1          1.3860  0.0135709700       IOD set for Fe3+ ion in "
            "TIP3P water from Li et al. JPCB, 2015, 119, 883\n"
            "  Y1          2.0000  0.2500             W. Cornell CH3SH and "
            "CH3SCH3 FEP's\n \n")
    out = mp.rename_frcmod(text, {"M1": "J1", "Y1": "Ja"})
    assert ("  J1          1.3860  0.0135709700       IOD set for Fe3+ ion in "
            "TIP3P water from Li et al. JPCB, 2015, 119, 883") in out
    assert ("  Ja          2.0000  0.2500             W. Cornell CH3SH and "
            "CH3SCH3 FEP's") in out
    assert "M1" not in out.replace("MCPB", "") and "Y1" not in out


@pytest.mark.parametrize("name", ["fe2s2-ox-mcpb", "fe3s4-ox-mcpb",
                                  "fe3s4-red-mcpb", "fe2s2-red-mcpb"])
def test_f298_harvested_package_defines_lj_for_every_new_type(name):
    """F298: every type the package declares (site.json 'tipos') has its MASS
    and NONB line in the package frcmod, and no MCPB name (M*, Y*) is left."""
    d = ms.METAL_DIR / name
    site = json.loads((d / "site.json").read_text(encoding="utf-8"))
    frc = (d / site["frcmod"][0]).read_text(encoding="utf-8").splitlines()
    sec, mass, nonb = None, set(), set()
    for line in frc[1:]:
        s = line.strip()
        if s in ("MASS", "BOND", "ANGL", "DIHE", "IMPR", "NONB"):
            sec = s
            continue
        if not s:
            continue
        if sec == "MASS":
            mass.add(s.split()[0])
        elif sec == "NONB":
            nonb.add(s.split()[0])
    types = {t for t, _, _ in site["tipos"]}
    assert types <= mass and types <= nonb
    assert not {t for t in mass | nonb if re.fullmatch(r"[MY]\d+", t)}


@pytest.mark.parametrize("key", [("FES", "ox"), ("F3S", "ox"),
                                 ("F3S", "red"), ("FES", "red")])
def test_harvested_oxidised_packages_load(key):
    """The harvested packages (MCPB.py + Psi4, the GPU station, RTX 5080,
    2026-11-23) are registered, add up to the charge of the state and
    declare the BS state of FES_STATES; the Fe and Cys counts match the
    cluster."""
    name = ms.FES_PACKAGES[key]
    assert name in ms.PACKAGES
    st = ms.FES_STATES[key]
    assert ms.package_charge(name) == st["model_charge"]
    s = ms.PACKAGES[name]["fes"]
    assert (s["cluster"], s["state"]) == key
    assert len(s["cys"]) == st["n_cys"]
    assert len({k.split("-")[0] for k in s["fe_s_r0"]}) == st["n_fe"]
    bs = s["derivacion"]["qm"]["broken_symmetry"]
    assert bs["hs_mult"] == st["hs_mult"] and tuple(bs["flip"]) == st["flip"]
    # broken symmetry kept in the ESP: the flipped Fe opposite to the rest
    spins = list(s["derivacion"]["qm"]["espines_fe_esp"].values())
    assert sum(x < 0 for x in spins) == 1 and sum(x > 0 for x in spins) == \
        st["n_fe"] - 1
    for _, f in ms.PACKAGES[name]["mol2"]:
        assert (ms.METAL_DIR / name / f).exists()


def test_harvested_fe2s2_ox_builds_the_site():
    """The real fe2s2-ox package assigns the four Cys of a [Fe2S2] (two per
    Fe) and the charge of the site is -2."""
    sites, warns = ms.detect(_system(), keep_ions=False, zn_water=None,
                             fes_state="ox")
    (s,) = sites
    assert s.package == "fe2s2-ox-mcpb" and s.charge == -2
    assert [r["resname"] for r in s.residues] == ["FSO"]
    assert sorted(lig["unidad"] for lig in s.ligands) == \
        ["CJ1", "CJ2", "CJ3", "CJ4"]


def _mol2_xyz(path):
    out, inside = {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@<TRIPOS>"):
            inside = line.strip() == "@<TRIPOS>ATOM"
            continue
        p = line.split()
        if inside and len(p) >= 9:
            out[p[1]] = tuple(float(x) for x in p[2:5])
    return out


@pytest.mark.parametrize("name,limit", [("fe2s2-ox-mcpb", 0.09),
                                        ("fe3s4-ox-mcpb", 0.17),
                                        ("fe3s4-red-mcpb", 0.20),
                                        ("fe2s2-red-mcpb", 0.21)])
def test_f299_r0_against_the_crystal_of_the_derivation(name, limit):
    """F299: the r0 (Seminario, B3LYP/6-31G* gas-phase optimum) of every
    Fe-S / Fe-SG bond against the crystal the model was cut from (the .mol2
    keep its coordinates: 1CZP, 7FD1). Measured 2026-11-23: up to +0.085 A in
    fe2s2-ox and up to +0.163 A (the Fe-mu3 S of the two parallel Fe) in
    fe3s4-ox; F340, 2026-11-24: up to +0.198 A in fe3s4-red (the Fe-SG of
    the Fe pair that takes the electron, Cys 8 and 16); 2026-11-24: up to
    +0.204 A in fe2s2-red (FE1-SG of Cys 46, the Fe(II), against the OXIDISED
    crystal 1CZP). A re-harvest that moves further from the crystal fails here
    and has to be looked at (README of metal)."""
    d = ms.METAL_DIR / name
    s = json.loads((d / "site.json").read_text(encoding="utf-8"))
    c = _mol2_xyz(d / f"{s['unit']}.mol2")
    dev = []
    for k, r0 in s["fe_s_r0"].items():
        a, b = k.split("-")
        dev.append(r0 - math.dist(c[a], c[b]))
    for cy in s["cys"]:
        sg = _mol2_xyz(d / f"{cy['unit']}.mol2")["SG"]
        dev.append(cy["r0"] - math.dist(c[cy["fe"]], sg))
    assert max(abs(x) for x in dev) <= limit


def _fes_derivation_system(name, rename):
    """The derivation crystal of a real package as a structure: cluster atoms
    from the unit .mol2 (renamed by `rename`, so that the crystal names do not
    help), the SG of each Cys unit with the resseq of site.json."""
    d = ms.METAL_DIR / name
    s = json.loads((d / "site.json").read_text(encoding="utf-8"))
    rn = s["cluster"]
    het = [_at("HETATM", rename.get(n, n), rn, "A", 300, xyz,
               "FE" if n.startswith("FE") else "S")
           for n, xyz in _mol2_xyz(d / f"{s['unit']}.mol2").items()]
    prot = [_at("ATOM", "SG", "CYS", "A", c["resseq"],
                _mol2_xyz(d / f"{c['unit']}.mol2")["SG"], "S")
            for c in s["cys"]]
    return s, het, prot


@pytest.mark.parametrize("name,rename", [
    ("fe2s2-ox-mcpb", {"FE1": "FE2", "FE2": "FE1", "S1": "S2", "S2": "S1"}),
    ("fe3s4-ox-mcpb", {"FE1": "FE3", "FE3": "FE4", "FE4": "FE1",
                       "S1": "S4", "S4": "S1"}),
    ("fe3s4-red-mcpb", {"FE1": "FE3", "FE3": "FE4", "FE4": "FE1",
                        "S1": "S4", "S4": "S1"}),
    ("fe2s2-red-mcpb", {"FE1": "FE2", "FE2": "FE1", "S1": "S2", "S2": "S1"})])
def test_f300_numbering_recovers_the_derivation_crystal(name, rename):
    """F300: on the crystal the package was derived from (the .mol2 keep its
    coordinates; the SG and resseq of each Cys unit), every Fe, sulfide and
    Cys gets back its own name. By r0 (until 2026-11-23) FES swapped FE1/FE2
    and F3S rotated the three Fe. The crystal names are scrambled so that
    only the environment can give them back."""
    s, het, prot = _fes_derivation_system(name, rename)
    sites, warns = ms.detect(het + prot, keep_ions=False, zn_water=None,
                             fes_state=s["state"])
    assert not warns
    (site,) = sites
    back = {v: k for k, v in rename.items()}
    for a in site.residues[0]["atoms"]:
        crystal = next(h for h in het if (h.x, h.y, h.z) ==
                       (a["x"], a["y"], a["z"]))
        assert a["name"] == back.get(crystal.name, crystal.name)
    got = {(x["resseq"], x["unidad"], x["metal_atom"]) for x in site.ligands}
    assert got == {(c["resseq"], c["unit"], c["fe"]) for c in s["cys"]}


FIX = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("pdb,state,expected", [
    # LINK records of the deposits: 1A70 FE1-C39/C44, FE2-C47/C77 (plant-type
    # Fd, the motif of 1CZP: C41/C46 -> FE1, C49/C79 -> FE2); 6FDR FE4-C8,
    # FE3-C16, FE1-C49 (as 7FD1)
    ("fes_1a70_site.pdb", "ox", {(39, "CJ1", "FE1"), (44, "CJ2", "FE1"),
                                 (47, "CJ3", "FE2"), (77, "CJ4", "FE2")}),
    ("fes_1a70_site.pdb", "red", {(39, "CK1", "FE1"), (44, "CK2", "FE1"),
                                  (47, "CK3", "FE2"), (77, "CK4", "FE2")}),
    ("f3s_6fdr_site.pdb", "ox", {(8, "CV1", "FE4"), (16, "CV2", "FE3"),
                                 (49, "CV3", "FE1")}),
    ("f3s_6fdr_site.pdb", "red", {(8, "CW1", "FE4"), (16, "CW2", "FE3"),
                                  (49, "CW3", "FE1")})])
def test_f300_homologous_crystals_follow_the_cys(pdb, state, expected):
    """F300: in 1A70 and 6FDR (the end-to-end tests of the packages) each Cys
    unit goes to the Cys at the same position as in the derivation and the
    Fe follows its Cys: same names as the deposit. By r0, 1A70 swapped the
    two Fe and 6FDR gave FE1 (the flipped one) to the Fe of Cys 8."""
    atoms = list(pdbio.iter_atoms(FIX / pdb))
    sites, warns = ms.detect(atoms, keep_ions=False, zn_water=None,
                             fes_state=state)
    assert not warns
    (s,) = sites
    assert {(x["resseq"], x["unidad"], x["metal_atom"])
            for x in s.ligands} == expected
    crystal = {(a.x, a.y, a.z): a.name for a in atoms if a.record == "HETATM"}
    # the Fe AND the sulfides (handedness against the 1st Cys) come out with
    # the names of the deposit, which follow the same chemical component
    assert all(a["name"] == crystal[(a["x"], a["y"], a["z"])]
               for a in s.residues[0]["atoms"])


def test_f300_another_binding_pattern_aborts(fake_package):
    """F300: if the Cys of each Fe are not at the positions of the derivation
    (here FE1 holds the 1st and 3rd in sequence, FE2 the 2nd and 4th), the
    asymmetric charges have no homologous place: abort and say how to give
    the roles by hand."""
    with pytest.raises(StageError, match="--fes-cys"):
        ms.detect(_system(resseqs=(10, 40, 15, 50)), keep_ions=False,
                  zn_water=None, fes_state="ox")


def test_f300_fes_cys_gives_the_roles(fake_package):
    """F300: --fes-cys lists the Cys of the structure in the order of the
    derivation Cys; the Fe follows them."""
    sites, _ = ms.detect(_system(resseqs=(10, 40, 15, 50)), keep_ions=False,
                         zn_water=None, fes_state="ox",
                         fes_cys=[[("A", 10), ("A", 40), ("A", 15),
                                   ("A", 50)]])
    (s,) = sites
    assert {(x["resseq"], x["unidad"], x["metal_atom"]) for x in s.ligands} \
        == {(10, "CJ1", "FE1"), (40, "CJ2", "FE1"), (15, "CJ3", "FE2"),
            (50, "CJ4", "FE2")}


def test_f300_fes_cys_with_other_residues_aborts(fake_package):
    with pytest.raises(StageError, match="bound to the cluster"):
        ms.detect(_system(resseqs=(10, 40, 15, 50)), keep_ions=False,
                  zn_water=None, fes_state="ox",
                  fes_cys=[[("A", 10), ("A", 40), ("A", 15), ("A", 51)]])


def test_f300_cys_of_two_chains_aborts(fake_package):
    """Sequence order across chains is not defined: --fes-cys is required."""
    atoms = _system()
    atoms[-1] = _at("ATOM", "SG", "CYS", "B", 50, SG_XYZ[3], "S")
    with pytest.raises(StageError, match="--fes-cys"):
        ms.detect(atoms, keep_ions=False, zn_water=None, fes_state="ox")


def test_f300_site_logs_the_assignment_by_cys(fake_package, caplog):
    """F300: the log says the Fe were assigned by their Cys (and which), no
    longer by r0."""
    import logging
    caplog.set_level(logging.INFO)
    ms.detect(_system(), keep_ions=False, zn_water=None, fes_state="ox")
    msg = " ".join(r.message for r in caplog.records)
    assert "F300" in msg and "by r0" not in msg
    assert "FE1 <- A:10, A:15" in msg


def test_f300_fes_cys_in_cli_and_state():
    from molechestra import s01_separate as sep
    from molechestra import state
    from molechestra.cli import build_parser
    assert "fes_cys" in state.STAGE_ARGS["separate"]
    a = build_parser().parse_args(["separate", "--structure", "x.pdb", "-o",
                                   "w", "--fes-cys", "A:39,A:44,A:47,A:77",
                                   "--fes-cys", "B:8,B:16,B:49"])
    assert sep.parse_fes_cys(a.fes_cys) == [
        [("A", 39), ("A", 44), ("A", 47), ("A", 77)],
        [("B", 8), ("B", 16), ("B", 49)]]
    with pytest.raises(Exception, match="CHAIN:NUM"):
        sep.parse_fes_cys(["39,44"])


def test_f300_separate_passes_fes_cys(monkeypatch):
    from molechestra import s01_separate as sep
    seen = {}

    def fake_detect(*_a, **kw):
        seen.update(kw)
        return [], []
    monkeypatch.setattr(sep.metalsites, "detect", fake_detect)
    monkeypatch.setattr(sep.metalsites, "save", lambda *a, **k: None)
    ctx = SimpleNamespace(args=SimpleNamespace(fes_state="ox",
                                               fes_cys=["A:1,A:2,A:3"]),
                          paths=SimpleNamespace(metal_sites_json=None))
    sep._metal_sites(ctx, [])
    assert seen["fes_cys"] == [[("A", 1), ("A", 2), ("A", 3)]]


def test_f304_reduced_fe2s2_flips_the_fe_of_the_first_two_cys():
    """F304: in the reduced plant-type Fd the Fe(II) is the Fe bound to the
    first two Cys of the motif (Cys 41 and 46; Dugad, La Mar, Banci & Bertini,
    Biochemistry 29 (1990) 2263, doi:10.1021/bi00461a009, NMR). The flipped
    Fe of the BS of [Fe2S2]+ is the Fe(II) (FES_STATES) and build_site.py
    numbers the Fe in the order of the derivation crystal (1CZP: FE1, FE2),
    so `flip` has to point at the Fe of Cys 41/46 of 1CZP."""
    s = json.loads((ms.METAL_DIR / "fe2s2-ox-mcpb" / "site.json")
                   .read_text(encoding="utf-8"))
    assert s["derivacion"]["pdb"] == "1CZP.pdb"   # same crystal as the red
    fe_order = sorted({c["fe"] for c in s["cys"]})
    flipped = fe_order[ms.FES_STATES[("FES", "red")]["flip"][0] - 1]
    first_two = sorted(s["cys"], key=lambda c: c["resseq"])[:2]
    assert {c["fe"] for c in first_two} == {flipped}


def test_f300_fes_cys_that_matches_no_cluster_aborts(fake_package):
    """Scientific review of F300: an explicit order that names no Cys of a
    cluster (wrong chain) was dropped in silence and the sequence order used."""
    with pytest.raises(StageError, match="none of those Cys"):
        ms.detect(_system(), keep_ions=False, zn_water=None, fes_state="ox",
                  fes_cys=[[("B", 10), ("B", 15), ("B", 40), ("B", 50)]])


def test_f300_two_fes_cys_for_one_cluster_abort(fake_package):
    with pytest.raises(StageError, match="one per cluster"):
        ms.detect(_system(), keep_ions=False, zn_water=None, fes_state="ox",
                  fes_cys=[[("A", 10), ("A", 15), ("A", 40), ("A", 50)],
                           [("A", 15), ("A", 10), ("A", 40), ("A", 50)]])


def test_f300_spacing_unlike_the_derivation_warns(fake_package, caplog):
    """Scientific review of F300: same binding pattern but other spacing of
    the Cys (10, 15, 40, 60 against 10, 15, 40, 50): assigned, with a
    warning that sequence order is not homology."""
    import logging
    caplog.set_level(logging.WARNING)
    sites, _ = ms.detect(_system(resseqs=(10, 15, 40, 60)), keep_ions=False,
                         zn_water=None, fes_state="ox")
    assert sites
    assert any("not spaced as in the derivation" in r.message
               for r in caplog.records)
    caplog.clear()
    ms.detect(_system(), keep_ions=False, zn_water=None, fes_state="ox")
    assert not any("not spaced" in r.message for r in caplog.records)


@pytest.mark.parametrize("fake_package", ["red"], indirect=True)
def test_f304_package_derived_with_another_flip_aborts(fake_package):
    """Scientific review of F304: a reduced package whose QM flipped another
    Fe than FES_STATES (the run queued on the GPU station has broken_symmetry 10 2)
    must not be used, nor its Fe(II) be reported on the wrong Fe."""
    ms.PACKAGES[fake_package]["fes"]["derivacion"]["qm"] = {
        "broken_symmetry": {"hs_mult": 10, "flip": [2]}}
    with pytest.raises(StageError, match="F304"):
        ms.detect(_system(), keep_ions=False, zn_water=None, fes_state="red")


@pytest.mark.parametrize("fake_package", ["red"], indirect=True)
def test_f304_reduced_package_whose_fe2_is_not_that_of_the_first_cys(
        fake_package, monkeypatch):
    """F304: in [Fe2S2]+ the flipped Fe has to be that of the 1st and 2nd
    Cys of the derivation (here the package says FE2 holds them)."""
    for c in ms.PACKAGES[fake_package]["fes"]["cys"]:
        c["fe"] = {"FE1": "FE2", "FE2": "FE1"}[c["fe"]]
    with pytest.raises(StageError, match="Dugad"):
        ms.detect(_system(), keep_ions=False, zn_water=None, fes_state="red")


def _frcmod_terms(path):
    """BOND r0 and ANGLE theta0 of a frcmod, keyed by the sorted type tuple."""
    bonds, angles, sec = {}, {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        head = line.strip()
        if head in ("BOND", "ANGL", "ANGLE", "DIHE", "IMPR", "NONB", "MASS"):
            sec = head
            continue
        p = line.split()
        if not p:
            continue
        t = p[0].split("-")
        if sec == "BOND" and len(t) == 2:
            bonds[tuple(sorted(t))] = float(p[2])
        elif sec in ("ANGL", "ANGLE") and len(t) == 3:
            angles[(min(t[0], t[2]), t[1], max(t[0], t[2]))] = float(p[2])
    return bonds, angles


def test_f310_fe3s4_ox_theta0_open_the_fe_fe_over_the_crystal():
    """F310: the Fe-Fe that the r0 and theta0 of fe3s4-ox imply through the
    mu3 S (V6; law of cosines) is 2.94-3.07 A, against 2.64-2.70 A between
    the Fe of the derivation crystal (7FD1, coordinates kept in F3O.mol2):
    the gas-phase optimum is in the Fe-S-Fe angles, not only in the r0. In
    the 6FDR MD (3 x 10 ns, the GPU station, 23/11) the cluster opened 0.13-0.25 A
    in Fe-Fe with the Fe-S within 0.06 A of the crystal. Measured state, not
    a target: a re-derivation that changes it fails here and F310 is updated."""
    d = ms.METAL_DIR / "fe3s4-ox-mcpb"
    bonds, angles = _frcmod_terms(d / "F3O.frcmod")
    implied = []
    for a, b in (("V1", "V2"), ("V1", "V3"), ("V2", "V3")):
        ra, rb = bonds[tuple(sorted((a, "V6")))], bonds[tuple(sorted((b, "V6")))]
        th = math.radians(angles[(a, "V6", b)])
        implied.append(math.sqrt(ra * ra + rb * rb - 2 * ra * rb * math.cos(th)))
    xyz = _mol2_xyz(d / "F3O.mol2")
    fe = [v for k, v in xyz.items() if k.upper().startswith("FE")]
    assert len(fe) == 3
    crystal = [math.dist(fe[i], fe[j]) for i in range(3) for j in range(i + 1, 3)]
    assert 2.60 <= min(crystal) and max(crystal) <= 2.75
    assert 2.90 <= min(implied) and max(implied) <= 3.10
    assert min(implied) - max(crystal) > 0.2


def _bs_guess(name, geometry):
    d = ms.METAL_DIR / name / "original"
    return json.loads((d / f"{geometry}_bs_guess.json")
                      .read_text(encoding="utf-8"))


@pytest.mark.parametrize("geometry", ["opt", "ref", "esp"])
def test_f340_fe3s4_red_keeps_the_extra_electron_on_the_fe_pair(geometry):
    """F340: in the BS of [Fe3S4]0 (M_S = 2 from 15) the flipped Fe keeps its
    five d electrons (the Fe(III)) and the extra electron, beta, can only go
    to the two Fe of alpha majority (the mixed-valence pair): against the
    same SCF of fe3s4-ox (same model, same geometry step) the flipped Fe
    keeps its |rho| and both Fe of the pair lose it, by a similar amount
    (delocalised pair, not one Fe(II)); the same trend as Table 2 of
    Carvalho & Swart 2014 (pair -0.14 each on reduction). Orderings only, no
    thresholds; the |rho| order lone Fe vs pair is NOT asserted (Table 2 has
    it the other way round, scientific review of F340). Measured
    2026-11-24 (the GPU station) flipped -3.78/-3.94/-3.78, pair
    +3.69/+3.72, +3.85/+3.85, +3.68/+3.71 (opt start, ref, ESP)."""
    red = _bs_guess("fe3s4-red-mcpb", geometry)
    ox = _bs_guess("fe3s4-ox-mcpb", geometry)
    assert (red["hs_mult"], red["mult"], red["n_volteados"]) == (15, 5, 5)
    assert red["energia_bs"] < red["energia_hs"]
    assert min(red["estabilidad_bs"]) > 0 and red["rotaciones"] == 0
    flip = str(red["fe_volteados"][0])
    rs, os_ = red["espines_bs"], ox["espines_bs"]
    pair = [k for k in rs if k != flip]
    assert rs[flip] < 0 and all(rs[k] > 0 for k in pair)
    # the electron went to the pair, not to the flipped Fe
    drop = [os_[k] - rs[k] for k in pair]
    assert all(x > 0 for x in drop)
    assert abs(abs(rs[flip]) - abs(os_[flip])) < min(drop)


def test_f340_fe3s4_red_flipped_fe_is_that_of_cys_49():
    """F340/F304: the Fe flipped in the derivation of [Fe3S4]0 (the lone
    Fe(III)) is FE1 of 7FD1, bound to Cys 49 (3rd in sequence), as in
    fe3s4-ox; which Fe is the Fe(III) in the protein has no source at hand
    (FES_STATES, our decision). It checks the convention (flip over the Fe
    sorted by name) and the Cys of FE1 in site.json; that the Fe flipped by
    the QM is that atom was checked by hand (SITE_large.pdb, F340)."""
    s = json.loads((ms.METAL_DIR / "fe3s4-red-mcpb" / "site.json")
                   .read_text(encoding="utf-8"))
    fe_order = sorted({c["fe"] for c in s["cys"]})
    flipped = fe_order[ms.FES_STATES[("F3S", "red")]["flip"][0] - 1]
    assert flipped == "FE1"
    assert [c["resseq"] for c in s["cys"] if c["fe"] == flipped] == [49]


def test_f340_fe3s4_red_theta0_close_the_pair_and_open_the_rest():
    """F340 (as F310 for fe3s4-ox): the Fe-Fe that r0 and theta0 imply
    through the mu3 S (W6) against the derivation crystal (7FD1, F3R.mol2).
    Measured 2026-11-24: FE3-FE4 (the pair that takes the electron) 2.695 A,
    within the crystal range 2.64-2.70; FE1-FE3 2.940 and FE1-FE4 2.923,
    +0.30 and +0.26 A over the same pairs in the crystal (2.639, 2.663), as
    in fe3s4-ox. Measured state, not a target."""
    d = ms.METAL_DIR / "fe3s4-red-mcpb"
    bonds, angles = _frcmod_terms(d / "F3R.frcmod")

    def implied(a, b):
        ra = bonds[tuple(sorted((a, "W6")))]
        rb = bonds[tuple(sorted((b, "W6")))]
        th = math.radians(angles[(a, "W6", b)])
        return math.sqrt(ra * ra + rb * rb - 2 * ra * rb * math.cos(th))

    xyz = _mol2_xyz(d / "F3R.mol2")
    crystal = [math.dist(xyz[a], xyz[b]) for a, b in
               (("FE1", "FE3"), ("FE1", "FE4"), ("FE3", "FE4"))]
    assert 2.60 <= min(crystal) and max(crystal) <= 2.75
    pair = implied("W2", "W3")                     # FE3-FE4
    rest = [implied("W1", "W2"), implied("W1", "W3")]
    assert min(crystal) <= pair <= max(crystal)
    assert min(rest) - max(crystal) > 0.2


@pytest.mark.parametrize("geometry", ["opt", "ref", "esp"])
def test_f385_fe2s2_red_flipped_fe_has_the_smaller_spin(geometry):
    """F385/F304: in the BS of [Fe2S2]+ (S = 1/2 from 10) the flipped Fe is
    the Fe(II) (4 unpaired d electrons) and must come out with the smaller
    |rho| of the two: the sign pattern alone does not tell the Fe(II) apart
    (scientific review of F304). Orderings only, no thresholds. Measured
    2026-11-24 (the GPU station): flipped -3.71/-3.60/-3.61 against +3.97/+3.88/
    +3.91 (ref, opt, ESP)."""
    g = _bs_guess("fe2s2-red-mcpb", geometry)
    assert (g["hs_mult"], g["mult"]) == (10, 2)
    assert g["energia_bs"] < g["energia_hs"]
    assert min(g["estabilidad_bs"]) > 0 and g["rotaciones"] == 0
    (flip,) = [str(f) for f in g["fe_volteados"]]
    rho = g["espines_bs"]
    (other,) = [k for k in rho if k != flip]
    assert rho[flip] < 0 < rho[other]
    assert abs(rho[flip]) < abs(rho[other])


def test_f385_fe2s2_red_flipped_fe_is_that_of_cys_41_46():
    """F385/F304: the Fe flipped in the derivation of [Fe2S2]+ (the Fe(II))
    is FE1 of 1CZP, bound to Cys 41 and 46 (1st and 2nd in sequence). It
    checks the convention (flip over the Fe sorted by name) and the Cys of
    FE1 in site.json."""
    s = json.loads((ms.METAL_DIR / "fe2s2-red-mcpb" / "site.json")
                   .read_text(encoding="utf-8"))
    fe_order = sorted({c["fe"] for c in s["cys"]})
    flipped = fe_order[ms.FES_STATES[("FES", "red")]["flip"][0] - 1]
    assert flipped == "FE1"
    assert [c["resseq"] for c in s["cys"] if c["fe"] == flipped] == [41, 46]
