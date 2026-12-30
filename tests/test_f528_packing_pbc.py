"""F528: the packing check (`membrane.worst_contact`) did not look at the
periodic images, so two heavy atoms of different molecules facing each other
across a face of the box were never seen as a clash.

What box: `worst_contact` only ever receives the PACKED PDB of a membrane
system (packmol-memgen output, before tleap). That system is orthorhombic
(`setBox vdw`, ntp=3); no truncated octahedron reaches this function (the
octahedra of tleap's `solvateOct` go through `s10_validate`, F540). The box
the MD will really have is the prmtop's BOX_DIMENSIONS: verified in WSL
(AmberTools 26, 2026-12-06) that `setBox vdw` + `saveamberparm` only
translates the coordinates of `loadpdb` rigidly, so the packed PDB with the
prmtop box gives the same minimum-image distances as the inpcrd.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from molechestra import geometry, membrane  # noqa: E402
from molechestra.errors import PreflightError  # noqa: E402


def _atom(resname, resseq, *, chain="W", name="O", elem="O",
          x=0.0, y=0.0, z=0.0, serial=1):
    return ("ATOM  " + f"{serial:>5}" + " " + f"{name:<4}"[:4] + " "
            + f"{resname:<4}"[:4] + chain + f"{resseq:>4}" + " " + "   "
            + f"{x:8.3f}{y:8.3f}{z:8.3f}" + f"{1.0:6.2f}{0.0:6.2f}"
            + " " * 10 + f"{elem:>2}")


def _pdb(tmp_path, lines, name="packed.pdb") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\nEND\n")
    return p


def _across_x(tmp_path):
    # two waters 0.8 A apart THROUGH the x face of a 40 x 40 x 80 A box;
    # inside the cell they are 39.2 A apart
    return _pdb(tmp_path, [
        _atom("WAT", 1, x=0.4, y=10.0, z=10.0, serial=1),
        _atom("WAT", 2, x=39.6, y=10.0, z=10.0, serial=2)])


BOX = (40.0, 40.0, 80.0)


# --------------------------------------------------------------------------- #
# geometry: minimum image                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("grid", [False, True])
def test_f528_close_pairs_sees_the_pair_across_the_face(monkeypatch, grid):
    if grid:
        monkeypatch.setitem(__import__("sys").modules, "scipy.spatial", None)
    xyz = np.array([[0.4, 10.0, 10.0], [39.6, 10.0, 10.0],
                    [20.0, 20.0, 40.0]])
    assert len(geometry.close_pairs(xyz, 2.0)) == 0
    pairs = geometry.close_pairs(xyz, 2.0, box=BOX)
    assert [tuple(map(int, p)) for p in pairs] == [(0, 1)]
    assert geometry.pbc_distance(xyz[0], xyz[1], BOX) == pytest.approx(0.8)


@pytest.mark.parametrize("grid", [False, True])
def test_f528_close_pairs_corner_and_outside_the_cell(monkeypatch, grid):
    # across a CORNER (three faces at once), and with coordinates outside
    # [0, L): packmol-memgen centres the bilayer at the origin and the
    # --pbc cell goes from -L/2 to L/2
    if grid:
        monkeypatch.setitem(__import__("sys").modules, "scipy.spatial", None)
    xyz = np.array([[-19.8, -19.8, -39.8], [19.8, 19.8, 39.8],
                    [0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])
    pairs = {tuple(map(int, p)) for p in geometry.close_pairs(xyz, 2.0,
                                                             box=BOX)}
    assert pairs == {(0, 1), (2, 3)}
    assert geometry.pbc_distance(xyz[0], xyz[1], BOX) == pytest.approx(
        (3 * 0.4 ** 2) ** 0.5)


@pytest.mark.parametrize("box", [(23.0, 31.0, 47.0), (5.0, 9.0, 9.0)])
def test_f528_periodic_grid_matches_brute_force(box):
    # the second box has 2 cells along x: two offsets land on the same cell
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-30.0, 30.0, size=(600, 3))
    grid = geometry._close_pairs_grid_pbc(xyz, 2.5, np.array(box))
    brute = set()
    for i in range(len(xyz)):
        for j in range(i + 1, len(xyz)):
            if geometry.pbc_distance(xyz[i], xyz[j], box) < 2.5:
                brute.add((i, j))
    assert {tuple(map(int, p)) for p in grid} == brute


def test_f528_kdtree_matches_the_periodic_grid():
    pytest.importorskip("scipy.spatial")
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-30.0, 30.0, size=(800, 3))
    box = np.array((23.0, 31.0, 47.0))
    tree = geometry._close_pairs_pbc(xyz, 2.0, box)
    grid = geometry._close_pairs_grid_pbc(xyz, 2.0, box)
    assert ({tuple(map(int, p)) for p in tree}
            == {tuple(map(int, p)) for p in grid})


def test_f528_box_too_small_or_not_orthorhombic_is_refused():
    xyz = np.zeros((2, 3))
    with pytest.raises(ValueError):
        geometry.close_pairs(xyz, 2.0, box=(3.0, 40.0, 40.0))
    with pytest.raises(ValueError):
        geometry.close_pairs(xyz, 2.0, box=(40.0, 40.0))


# --------------------------------------------------------------------------- #
# worst_contact / check_packing                                                #
# --------------------------------------------------------------------------- #
def test_f528_worst_contact_sees_the_clash_across_the_face(tmp_path):
    pdb = _across_x(tmp_path)
    # without a box: what the check always did (in-cell only)
    assert membrane.worst_contact(pdb) == (None, 0, 0)
    worst, n_cut, n_tol = membrane.worst_contact(pdb, box=BOX)
    assert worst == pytest.approx(0.8, abs=0.01)
    assert (n_cut, n_tol) == (1, 1)


def test_f528_same_molecule_across_the_face_is_not_a_clash(tmp_path):
    # a lipid (PA/PC/OL with the same number) cut by the face: its own
    # atoms are not a clash, wherever its images fall
    pdb = _pdb(tmp_path, [
        _atom("PA", 7, chain="A", name="C12", elem="C", x=0.4, serial=1),
        _atom("PC", 7, chain="A", name="P31", elem="P", x=39.4, serial=2)])
    assert membrane.worst_contact(pdb, box=BOX) == (None, 0, 0)


def test_f528_cutoff_is_still_the_validate_one(tmp_path):
    # the threshold does not change: 1.7 A across the face is < 2 A (counted)
    # but not below PACKING_CUTOFF (= geometry.OVERLAP_CUTOFF_HEAVY)
    assert membrane.PACKING_CUTOFF == geometry.OVERLAP_CUTOFF_HEAVY
    d = membrane.PACKING_CUTOFF + 0.2
    pdb = _pdb(tmp_path, [
        _atom("WAT", 1, x=d / 2, serial=1),
        _atom("WAT", 2, x=40.0 - d / 2, serial=2)])
    worst, n_cut, n_tol = membrane.worst_contact(pdb, box=BOX)
    assert worst == pytest.approx(d, abs=0.01)
    assert (n_cut, n_tol) == (0, 1)


def test_f528_check_packing_with_box_aborts_and_says_periodic(tmp_path):
    log = tmp_path / "packmol.log"
    log.write_text("")
    pdb = _across_x(tmp_path)
    membrane.check_packing(pdb, log)          # in-cell: nothing to see
    with pytest.raises(PreflightError, match="periodic"):
        membrane.check_packing(pdb, log, box=BOX)


# --------------------------------------------------------------------------- #
# s09: the check is repeated with the box the prmtop really has                #
# --------------------------------------------------------------------------- #
class _Stop(Exception):
    pass


def _run_tleap_membrane(tmp_path, monkeypatch, fake_check):
    """`_tleap_membrane` with every external step faked; stops at
    `leaflet_areas`, which comes right after the periodic check."""
    from molechestra import s09_tleap
    from molechestra.context import Ctx

    (tmp_path / "complex_tleap.pdb").write_text("END\n")
    monkeypatch.setattr(membrane, "available_charges",
                        lambda *a, **k: {"POPC": 0})
    monkeypatch.setattr(s09_tleap, "_non_standard_charge", lambda ctx: 0)
    monkeypatch.setattr(s09_tleap, "run_script", lambda *a, **k: None)
    monkeypatch.setattr(membrane, "check_packing", fake_check)
    monkeypatch.setattr(membrane, "check_bilayer",
                        lambda *a, **k: SimpleNamespace(modular={"PC": 1}))
    monkeypatch.setattr(membrane, "check_solute_order", lambda *a, **k: None)
    monkeypatch.setattr(membrane, "packmol_box", lambda p: (40.0, 40.0, 81.0))
    # F569: the salt step reads the packed PDB, which nothing writes here
    monkeypatch.setattr(s09_tleap, "membrane_salt",
                        lambda *a, **k: {"pairs": 0, "n_waters": 0})
    monkeypatch.setattr(s09_tleap, "_require_topology", lambda *a: None)
    monkeypatch.setattr(s09_tleap, "_scan_leap_log", lambda *a: None)
    monkeypatch.setattr(membrane, "compare_box", lambda *a: None)
    monkeypatch.setattr(membrane, "prmtop_box", lambda p: (42.5, 42.5, 85.0))

    def stop(*a, **k):
        raise _Stop

    monkeypatch.setattr(membrane, "leaflet_areas", stop)
    args = argparse.Namespace(
        membrane="POPC", membrane_ratio=None, membrane_count=None,
        membrane_preoriented=False, membrane_dist=None,
        membrane_dist_wat=None, membrane_nloop=None,
        membrane_lip_offset=None, membrane_pbc=True,
        # nothing orients here: PPM3 (the default, F745) and, since F747,
        # memembed run real programs before packing, which these tests
        # do not exercise
        membrane_orient="preoriented")
    paths = SimpleNamespace(prmtop=tmp_path / "SYS.prmtop",
                            inpcrd=tmp_path / "SYS.inpcrd",
                            solv_pdb=tmp_path / "SYS_solv.pdb")
    for f in vars(paths).values():
        f.write_text("written by tleap\n")
    paths.salt_placement_json = tmp_path / "salt_placement.json"   # F569
    ctx = Ctx(args=args, paths=paths, state=None, work=tmp_path)
    s09_tleap._tleap_membrane(
        ctx, header="", bonds="", pdb_tleap="complex_tleap.pdb", since=0,
        protein_ff="", water="tip3p", gaff="gaff2", salt_mM=150.0,
        cation="Na+", anion="Cl-", has_metals=False, ion_model="126",
        ff_origin=None)
    return paths


def test_f528_tleap_membrane_checks_again_with_the_prmtop_box(
        tmp_path, monkeypatch):
    calls = []

    def fake_check(pdb, log, **kw):
        calls.append(kw.get("box"))
        return (2.5, 0)

    with pytest.raises(_Stop):
        _run_tleap_membrane(tmp_path, monkeypatch, fake_check)
    # first in-cell (before tleap, to stop early), then with the REAL box
    assert calls == [None, (42.5, 42.5, 85.0)]


def test_f528_periodic_clash_does_not_leave_the_topology(
        tmp_path, monkeypatch):
    # validate does not look at periodic images (F540): a prmtop left on
    # disk after this abort would pass a later `validate`/`md-inputs` by hand
    def fake_check(pdb, log, **kw):
        if kw.get("box") is not None:
            raise PreflightError("clash across the face")
        return (2.5, 0)

    with pytest.raises(PreflightError):
        _run_tleap_membrane(tmp_path, monkeypatch, fake_check)
    for name in ("SYS.prmtop", "SYS.inpcrd", "SYS_solv.pdb"):
        assert not (tmp_path / name).exists(), name
