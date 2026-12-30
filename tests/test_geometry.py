"""Geometry checks that minimisation does not fix (geometry.py).

Origin: the six `3ZDN_*_loop_m*` (2026-10-06) passed 'validate' with a PDBFixer
loop that carried D amino acids and non-Pro cis peptides, and died at step 0
of heating.
"""

from __future__ import annotations

import itertools
import sys
import types

import numpy as np
import pytest

from molechestra import geometry as g

# L-alanine, ideal CCD coordinates (ALA)
ALA_L = {"N": (-0.966, 0.493, 1.500), "CA": (0.257, 0.418, 0.692),
         "C": (-0.094, 0.017, -0.716), "CB": (1.204, -0.620, 1.296)}


def _mirror(at):
    return {k: (-x, y, z) for k, (x, y, z) in at.items()}


def test_l_chirality_and_its_d_mirror():
    """The CA-N-C-CB improper of an L residue is ~ +34 degrees; the mirror is D."""
    a = {k: np.array(v) for k, v in ALA_L.items()}
    w = g.dihedral(a["CA"], a["N"], a["C"], a["CB"])
    assert 25 < w < 45
    assert not g.is_d(a["CA"], a["N"], a["C"], a["CB"])
    d = {k: np.array(v) for k, v in _mirror(ALA_L).items()}
    assert g.is_d(d["CA"], d["N"], d["C"], d["CB"])


def _omega(degrees):
    """CA_i, C_i, N_j, CA_j with the requested dihedral."""
    t = np.radians(degrees)
    return (np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]),
            np.array([1.33, 0.0, 0.0]),
            np.array([1.33 + 0.5, np.cos(t), np.sin(t)]))


@pytest.mark.parametrize("degrees,cis", [(180, False), (-170, False),
                                        (0, True), (-6, True), (30, True)])
def test_omega_cis_and_trans(degrees, cis):
    assert g.is_cis(*_omega(degrees)) is cis
    assert abs(abs(g.dihedral(*_omega(degrees))) - abs(degrees)) < 1e-6


def _res(label, resname, at, bonded=True):
    return {"etiqueta": label, "resname": resname, "unido_al_anterior": bonded,
            "atomos": {k: np.array(v) for k, v in at.items()}}


def _peptide_pair(degrees, resname_j="ALA", bonded=True):
    ca_i, c_i, n_j, ca_j = _omega(degrees)
    return [_res("A1", "ALA", {"CA": ca_i, "C": c_i}),
            _res("X2", resname_j, {"N": n_j, "CA": ca_j}, bonded)]


def test_check_residues_flags_non_pro_cis():
    assert g.check_residues(_peptide_pair(180))["cis"] == []
    cis = g.check_residues(_peptide_pair(3))["cis"]
    assert [(a, b) for a, b, _ in cis] == [("A1", "X2")]


def test_cis_with_proline_or_without_bond_does_not_count():
    """X-Pro cis is normal; and between two unbonded residues there is no omega."""
    assert g.check_residues(_peptide_pair(3, "PRO"))["cis"] == []
    assert g.check_residues(_peptide_pair(3, bonded=False))["cis"] == []


def test_check_residues_flags_d_but_not_gly_or_non_amino_acids():
    d = [_res("ALA5", "ALA", _mirror(ALA_L)),
         _res("GLY6", "GLY", _mirror(ALA_L)),     # no real CB: does not count
         _res("LIG1", "LIG", _mirror(ALA_L)),     # not an amino acid
         _res("ALA7", "ALA", ALA_L)]
    assert g.check_residues(d)["d"] == ["ALA5"]


def test_amber_variants_are_checked_too():
    for name in ("HIE", "CYX", "ASH", "GLH", "LYN"):
        assert g.check_residues([_res("r", name, _mirror(ALA_L))])["d"] == ["r"]


# Leu228 of 3ZDN as PDBFixer completed it: CD1 where CD2 goes
LEU228_CROSSED = {"CA": (-17.651, -33.261, 32.222), "CB": (-18.713, -33.228, 33.320),
                  "CG": (-19.475, -34.459, 33.795), "CD2": (-19.860, -35.278, 32.564),
                  "CD1": (-18.404, -35.308, 34.401)}


def _swap(at, a, b):
    out = dict(at)
    out[a], out[b] = at[b], at[a]
    return out


def test_crossed_leu_methyls_and_their_fix():
    assert g.check_residues([_res("L", "LEU", LEU228_CROSSED)])["metilos"] == ["L"]
    good = _swap(LEU228_CROSSED, "CD1", "CD2")
    assert g.check_residues([_res("L", "LEU", good)])["metilos"] == []
    # the same geometry with Val names (CB, CA, CG1, CG2)
    val = {"CB": LEU228_CROSSED["CG"], "CA": LEU228_CROSSED["CB"],
           "CG1": LEU228_CROSSED["CD1"], "CG2": LEU228_CROSSED["CD2"]}
    assert g.check_residues([_res("V", "VAL", val)])["metilos"] == ["V"]


def test_inverted_cb_of_ile_and_thr():
    """Ile/Thr carry the opposite sign to Leu/Val in the CB improper."""
    ile = {"CB": LEU228_CROSSED["CG"], "CA": LEU228_CROSSED["CB"],
           "CG1": LEU228_CROSSED["CD1"], "CG2": LEU228_CROSSED["CD2"]}
    assert g.check_residues([_res("I", "ILE", ile)])["estereo"] == []
    allo = _swap(ile, "CG1", "CG2")
    assert g.check_residues([_res("I", "ILE", allo)])["estereo"] == ["I"]
    thr = {"CB": ile["CB"], "CA": ile["CA"], "OG1": ile["CG2"], "CG2": ile["CG1"]}
    assert g.check_residues([_res("T", "THR", thr)])["estereo"] == ["T"]


def test_pairs_to_swap_include_the_h():
    names = ["CG", "CD1", "CD2", "HG", "HD11", "HD12", "HD13", "HD21",
               "HD22", "HD23"]
    assert g.pairs_to_swap("LEU", names) == [
        ("CD1", "CD2"), ("HD11", "HD21"), ("HD12", "HD22"), ("HD13", "HD23")]
    assert g.pairs_to_swap("VAL", ["CG1", "CG2", "HG11", "HG21"]) == [
        ("CG1", "CG2"), ("HG11", "HG21")]
    assert g.pairs_to_swap("ALA", ["CB"]) == []


def test_fix_methyls_on_a_fixer():
    pytest.importorskip("openmm")
    from openmm import unit
    from openmm.app import Element, Topology

    from molechestra import loops

    top = Topology()
    res = top.addResidue("LEU", top.addChain("A"), id="228")
    names = list(LEU228_CROSSED)
    for n in names:
        top.addAtom(n, Element.getBySymbol("C"), res)
    fixer = types.SimpleNamespace(
        topology=top, positions=unit.Quantity(
            [np.array(LEU228_CROSSED[n]) / 10 for n in names], unit.nanometer))
    assert loops.fix_methyls(fixer) == ["LEU228A"]
    xyz = np.array(fixer.positions.value_in_unit(unit.angstrom))
    at = dict(zip(names, xyz))
    assert np.allclose(at["CD1"], LEU228_CROSSED["CD2"])
    assert not g.swapped_methyls("LEU", at)
    assert loops.fix_methyls(fixer) == []


def test_close_pairs_scipy_and_grid_agree():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 12, size=(400, 3))
    ref = {tuple(p) for p in g.close_pairs(xyz, 1.3)}
    grid = {tuple(p) for p in g._close_pairs_grid(xyz, 1.3)}
    brute = {(i, j) for i in range(len(xyz)) for j in range(i + 1, len(xyz))
              if np.linalg.norm(xyz[i] - xyz[j]) < 1.3}
    assert ref == grid == brute and brute


def test_overlaps_exclude_bonded_atoms():
    xyz = [(0, 0, 0), (0.96, 0, 0),     # bonded O-H: not an overlap
           (5, 5, 5), (5.4, 5, 5)]      # two loose atoms on top of each other
    out = g.overlaps(xyz, [(0, 1)])
    assert [(i, j) for i, j, _ in out] == [(2, 3)]
    assert out[0][2] == pytest.approx(0.4)


def test_heavy_atom_overlaps_have_their_own_cutoff():
    """A C at 1.07 A from an N (3ZDN Lys448) passed the general 0.7 cutoff."""
    xyz = [(0, 0, 0), (1.07, 0, 0),     # C ... N, not bonded
           (5, 5, 5), (5.97, 5, 5)]     # H ... H at 0.97 (5G6R, harmless)
    assert g.overlaps(xyz, []) == []
    out = g.overlaps(xyz, [], heavy=[True, True, False, False])
    assert [(i, j) for i, j, _ in out] == [(0, 1)]


# --------------------------------------------------------------------------- #
# validate: the check on the final topology                                   #
# --------------------------------------------------------------------------- #
def _fake_parmed(monkeypatch, residues, bonds=()):
    """residues: [(resname, number, {name: xyz})]. Bonds N to the previous C.
    Like parmed with a prmtop: `number` is the 0-based index (F82)."""
    atoms, res_objs = [], []
    for name, num, at in residues:
        r = types.SimpleNamespace(name=name, number=num - 1, idx=num - 1,
                                  atoms=[])
        for n, (x, y, z) in at.items():
            a = types.SimpleNamespace(name=n, residue=r, idx=len(atoms),
                                      xx=x, xy=y, xz=z, bond_partners=[])
            r.atoms.append(a)
            atoms.append(a)
        res_objs.append(r)
    bond_pairs = []
    for prev, r in itertools.pairwise(res_objs):
        c = next((a for a in prev.atoms if a.name == "C"), None)
        n = next((a for a in r.atoms if a.name == "N"), None)
        if c is not None and n is not None:
            c.bond_partners.append(n)
            n.bond_partners.append(c)
            bond_pairs.append((c, n))
    st = types.SimpleNamespace(
        atoms=atoms, residues=res_objs,
        bonds=[types.SimpleNamespace(atom1=a, atom2=b) for a, b in bond_pairs])
    monkeypatch.setitem(sys.modules, "parmed",
                        types.SimpleNamespace(load_file=lambda *a, **k: st))


def test_validate_detects_d_and_overlaps(tmp_path, monkeypatch):
    from molechestra import s10_validate as v

    d = _mirror(ALA_L)
    far = {k: (x + 20, y, z) for k, (x, y, z) in ALA_L.items()}
    on_top = {"N": (40.0, 0, 0), "CA": (40.3, 0, 0)}  # N-CA at 0.3 A, not bonded
    _fake_parmed(monkeypatch, [("ALA", 1, d), ("ALA", 2, far),
                                ("WAT", 3, on_top)])
    geo = v._protein_geometry(tmp_path / "x", tmp_path / "y")
    assert geo["d"] == ["ALA1"]
    assert [(a, b) for a, b, _ in geo["solapes"]] == [("WAT3@N", "WAT3@CA")]


def test_validate_healthy_geometry(tmp_path, monkeypatch):
    from molechestra import s10_validate as v

    _fake_parmed(monkeypatch, [("ALA", 1, ALA_L)])
    assert v._protein_geometry(tmp_path / "x", tmp_path / "y") == {
        "d": [], "cis": [], "estereo": [], "metilos": [],
        # F881: the length of the peptide bonds, here all normal
        "peptide": [], "solapes": [],
        # F234: how many of the overlaps fall between two lipids. It decides
        # where the user is sent (bilayer packing versus a modelled loop)
        "solapes_entre_lipidos": 0,
        # F540: overlaps through a face of the box, and the bulk-solvent
        # ones that only warn
        "solapes_por_el_borde": 0, "solapes_solvente_borde": []}


def test_validate_detects_crossed_methyls(tmp_path, monkeypatch):
    from molechestra import s10_validate as v

    _fake_parmed(monkeypatch, [("LEU", 228, LEU228_CROSSED)])
    geo = v._protein_geometry(tmp_path / "x", tmp_path / "y")
    assert geo["metilos"] == ["LEU228"]


def test_validate_does_not_measure_omega_across_a_skipped_renamed_residue(tmp_path,
                                                               monkeypatch):
    """F81: 5CPA with MCPB gave ILE67-SER69, ARG70-TRP72 and ILE194-SER196 as
    CIS: HE1/GU1/HE2 are not in AMINO_ACIDS, they were skipped, and the N of the
    next residue (bonded to the C of HE1) was taken as bonded to ILE67. That
    omega is between atoms that are not bonded."""
    from molechestra import s10_validate as v

    ala1 = {"N": (-1.0, -1.0, 0.0), "CA": (0.0, 0.0, 0.0), "C": (1.5, 0.0, 0.0)}
    he1 = {"N": (30.0, 0.0, 0.0), "CA": (31.4, 0.0, 0.0), "C": (32.9, 0.0, 0.0)}
    ala3 = {"N": (2.5, 1.0, 0.0), "CA": (1.5, 2.0, 0.0), "C": (1.5, 3.5, 0.0)}
    _fake_parmed(monkeypatch, [("ALA", 1, ala1), ("HE1", 2, he1),
                                ("ALA", 3, ala3)])
    geo = v._protein_geometry(tmp_path / "x", tmp_path / "y")
    assert geo["cis"] == []
    # with the same pair CONSECUTIVE and bonded, it is cis
    _fake_parmed(monkeypatch, [("ALA", 1, ala1), ("ALA", 3, ala3)])
    geo = v._protein_geometry(tmp_path / "x", tmp_path / "y")
    assert [(a, b) for a, b, _ in geo["cis"]] == [("ALA1", "ALA3")]


def test_validate_labels_with_pdb_numbering_not_the_index(
        tmp_path, monkeypatch):
    """F82: parmed gives each residue of a prmtop without RESIDUE_NUMBER its
    0-based index as `number`; validate said SER196 - TYR197 for the cis
    Ser197-Tyr198 of 5CPA (and LEU227 for Leu228 of 3ZDN)."""
    from molechestra import pdbio
    from molechestra import s10_validate as v

    ala1 = {"N": (-1.0, -1.0, 0.0), "CA": (0.0, 0.0, 0.0), "C": (1.5, 0.0, 0.0)}
    ala3 = {"N": (2.5, 1.0, 0.0), "CA": (1.5, 2.0, 0.0), "C": (1.5, 3.5, 0.0)}
    _fake_parmed(monkeypatch, [("SER", 1, ala1), ("TYR", 2, ala3)])
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("".join(
        pdbio.format_atom(pdbio.Atom("ATOM", i, "CA", rn, "A", rs, 0.0, 0.0,
                                     0.0, "C"), serial=i) + "\n"
        for i, (rn, rs) in enumerate([("SER", 197), ("TYR", 198)], 1)))
    labels = v._labels(pdb)
    assert labels == {1: "197A", 2: "198A"}
    geo = v._protein_geometry(tmp_path / "x", tmp_path / "y", labels)
    assert [(a, b) for a, b, _ in geo["cis"]] == [("SER197A", "TYR198A")]
    # without complex.pdb: the tleap index (1-based), never the 0-based one
    assert v._labels(tmp_path / "missing.pdb") == {}
    geo = v._protein_geometry(tmp_path / "x", tmp_path / "y", {})
    assert [(a, b) for a, b, _ in geo["cis"]] == [("SER1", "TYR2")]


def test_validate_without_parmed_does_not_break(tmp_path, monkeypatch):
    import builtins

    real = builtins.__import__

    def without_parmed(name, *a, **k):
        if name == "parmed":
            raise ImportError
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", without_parmed)
    from molechestra import s10_validate as v
    assert v._protein_geometry(tmp_path / "x", tmp_path / "y") is None


# --------------------------------------------------------------------------- #
# loops: choosing among attempts                                               #
# --------------------------------------------------------------------------- #
def test_loops_aborts_if_no_attempt_is_healthy(tmp_path, monkeypatch):
    from molechestra import loops
    from molechestra.errors import StageError

    pytest.importorskip("openmm")
    fixer = types.SimpleNamespace(topology=None, positions=[])
    monkeypatch.setattr(loops, "_build",
                        lambda e, m, seed=None: (fixer, {(0, 3): ["GLY"]}, [],
                                                 {"k"}, set()))
    monkeypatch.setattr(loops, "_angstrom", lambda p: np.zeros((0, 3)))
    monkeypatch.setattr(loops, "_refine", lambda *a, **k: (1.0, []))
    monkeypatch.setattr(loops, "check_model",
                        lambda *a: {"d": ["ASP35A"], "cis": [],
                                         "choques": []})
    with pytest.raises(StageError, match="none of the 3 models"):
        loops.model_missing_loops(tmp_path / "e.pdb", tmp_path / "s.pdb",
                                  attempts=3)


def test_loops_picks_the_lowest_energy_healthy_one(tmp_path, monkeypatch):
    from molechestra import loops

    pytest.importorskip("openmm")
    energies = iter([50.0, 10.0, 30.0])
    healthy = iter([True, False, True])        # the E=10 one has a D
    state = {}

    def build(e, m, seed=None):           # F556: each attempt gets a seed
        state["n"] = state.get("n", 0) + 1
        f = types.SimpleNamespace(topology=None, positions=[state["n"]])
        return f, {(0, 3): ["GLY"]}, [], {"k"}, set()

    def check(*a):
        if state.get("raw_done") != state["n"]:
            state["raw_done"] = state["n"]
            return {"d": ["X"], "cis": [], "choques": []}   # raw PDBFixer
        return {"d": [] if next(healthy) else ["X"], "cis": [], "choques": []}

    written = {}
    monkeypatch.setattr(loops, "_build", build)
    monkeypatch.setattr(loops, "_angstrom", lambda p: np.zeros((0, 3)))
    monkeypatch.setattr(loops, "_refine", lambda *a, **k: (next(energies), []))
    monkeypatch.setattr(loops, "check_model", check)
    import openmm.app
    monkeypatch.setattr(openmm.app.PDBFile, "writeFile",
                        staticmethod(lambda t, p, fh, keepIds=True:
                                     (written.update(p=p), fh.write("X"))))
    info = loops.model_missing_loops(tmp_path / "e.pdb", tmp_path / "s.pdb",
                                     attempts=3)
    assert info["qc"]["elegido"] == 3          # E=30, the lowest healthy one
    assert written["p"] == [3]
    assert [i["ok"] for i in info["qc"]["intentos"]] == [True, False, True]
