"""F540: the overlap check of `validate` (`geometry.overlaps` on the inpcrd)
only looked for pairs inside the cell. tleap's truncated octahedron
(`solvateOct`) is written as a triclinic cell (a = b = c, angles
109.4712206), where the minimum image is not a rounding per axis.

Measured (WSL, AmberTools 26, 2026-12-09; 6 proteins x {oct, box} x buffer
{8, 10, 12} A, n = 36): every octahedron but three had water O-O pairs below
2.2 A through a face (one, 1CRN oct 12 A, two pairs at 1.39 A, below
OVERLAP_CUTOFF_HEAVY); the rectangular boxes had no pair within 2.6 A
through a face. See ANALISIS.md F540.
"""
from __future__ import annotations

import itertools

import pytest

np = pytest.importorskip("numpy")

from molechestra import geometry  # noqa: E402

OCT_ANGLE = 109.4712206
OCT = (40.0, 40.0, 40.0, OCT_ANGLE, OCT_ANGLE, OCT_ANGLE)
ORTHO = (40.0, 40.0, 80.0)


def _no_scipy(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "scipy.spatial", None)


def _brute(xyz, cutoff, box):
    """Reference: explicit images -2..2 of the three cell vectors."""
    H = geometry.cell_matrix(box)
    best = np.full((len(xyz), len(xyz)), np.inf)
    for n in itertools.product(range(-2, 3), repeat=3):
        T = np.array(n, dtype=float) @ H
        d = np.linalg.norm(xyz[:, None, :] - (xyz + T)[None, :, :], axis=-1)
        best = np.minimum(best, d)
    i, j = np.nonzero(np.triu(best < cutoff, k=1))
    out = {(int(a), int(b)): float(best[a, b]) for a, b in zip(i, j)}
    return out


def _fold(p, box):
    H = geometry.cell_matrix(box)
    f = np.asarray(p) @ np.linalg.inv(H)
    return (f - np.floor(f)) @ H


@pytest.mark.parametrize("grid", [False, True])
def test_f540_orthorhombic_clash_across_the_face_is_seen(monkeypatch, grid):
    if grid:
        _no_scipy(monkeypatch)
    # two water O 1.0 A apart THROUGH the x face; 39.0 A inside the cell
    xyz = np.array([[0.5, 10.0, 10.0], [39.5, 10.0, 10.0]])
    heavy = [True, True]
    assert geometry.overlaps(xyz, [], heavy=heavy) == []
    got = geometry.overlaps(xyz, [], heavy=heavy, box=ORTHO)
    assert [(i, j) for i, j, _ in got] == [(0, 1)]
    assert got[0][2] == pytest.approx(1.0, abs=1e-3)
    # the same with the six numbers of an inpcrd
    got6 = geometry.overlaps(xyz, [], heavy=heavy, box=ORTHO + (90.0,) * 3)
    assert got6 == got


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("step", [(-1, -1, -1), (1, 0, 0), (1, 1, 0),
                                  (0, 1, -1), (1, -1, 1)])
def test_f540_octahedron_clash_across_the_face_is_seen(monkeypatch, grid,
                                                       step):
    if grid:
        _no_scipy(monkeypatch)
    H = geometry.cell_matrix(OCT)
    # p next to the faces the step crosses; q = p + a step of 0.015 in
    # fractional units, folded back into the cell: far apart in the cell,
    # |step| apart through the faces
    fp = np.array([0.5 if s == 0 else (0.995 if s > 0 else 0.005)
                   for s in step])
    delta = 0.015 * np.array(step, dtype=float) @ H
    p = fp @ H
    xyz = np.array([p, _fold(p + delta, OCT)])
    d_true = float(np.linalg.norm(delta))
    assert d_true < geometry.OVERLAP_CUTOFF_HEAVY
    assert np.linalg.norm(xyz[0] - xyz[1]) > 20.0         # far in the cell
    assert geometry.overlaps(xyz, [], heavy=[True, True]) == []
    got = geometry.overlaps(xyz, [], heavy=[True, True], box=OCT)
    assert [(i, j) for i, j, _ in got] == [(0, 1)]
    assert got[0][2] == pytest.approx(d_true, abs=1e-3)


@pytest.mark.parametrize("box", [OCT, ORTHO, (30.0, 35.0, 40.0, 80.0, 95.0,
                                                 100.0)])
@pytest.mark.parametrize("grid", [False, True])
def test_f540_close_pairs_cell_matches_explicit_images(monkeypatch, box, grid):
    if grid:
        _no_scipy(monkeypatch)
    rng = np.random.default_rng(42)
    H = geometry.cell_matrix(box)
    # points anywhere (not folded): the function must fold them itself
    xyz = rng.uniform(-0.5, 1.5, size=(250, 3)) @ H
    cutoff = 3.0
    pairs, dists = geometry.close_pairs_cell(xyz, cutoff, box)
    ref = _brute(xyz, cutoff, box)
    got = {(int(i), int(j)): float(d) for (i, j), d in zip(pairs, dists)}
    assert set(got) == set(ref)
    assert len(ref) > 10
    for k, d in ref.items():
        assert got[k] == pytest.approx(d, abs=1e-9)


@pytest.mark.parametrize("box", [OCT, ORTHO])
def test_f540_clean_system_has_no_overlaps(box):
    # a lattice of points 3 A apart folded into the cell: the closest pair,
    # inside or through any face, is well above OVERLAP_CUTOFF_HEAVY
    rng = np.random.default_rng(7)
    H = geometry.cell_matrix(box)
    xyz = rng.uniform(0.0, 1.0, size=(3000, 3)) @ H
    pairs, dists = geometry.close_pairs_cell(xyz, 3.0, box)
    far = np.ones(len(xyz), dtype=bool)
    for (i, j), d in zip(pairs, dists):
        if far[i] and far[j]:
            far[j] = False                       # thin to > 3 A everywhere
    xyz = xyz[far]
    assert geometry.overlaps(xyz, [], heavy=[True] * len(xyz), box=box) == []


def test_f540_bonded_pair_across_the_face_is_not_an_overlap():
    # an O-H cut by the face (the inpcrd keeps molecules whole, but a folded
    # copy must not turn the bond into a clash)
    xyz = np.array([[0.3, 5.0, 5.0], [39.74, 5.0, 5.0]])     # 0.96 A
    assert geometry.overlaps(xyz, [(0, 1)], box=ORTHO) == []
    assert [x[:2] for x in geometry.overlaps(xyz, [], box=ORTHO)] == [(0, 1)]


def test_f540_cutoff_wider_than_the_cell_is_refused():
    with pytest.raises(ValueError, match="opposite faces"):
        geometry.close_pairs_cell(np.zeros((2, 3)), 35.0, OCT)
    with pytest.raises(ValueError):
        geometry.cell_matrix((10.0, 10.0))


def test_f540_cell_matrix_of_the_truncated_octahedron():
    H = geometry.cell_matrix(OCT)
    np.testing.assert_allclose(np.linalg.norm(H, axis=1), 40.0)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        cos = H[a] @ H[b] / 1600.0
        assert np.degrees(np.arccos(cos)) == pytest.approx(OCT_ANGLE)
    np.testing.assert_allclose(geometry.cell_matrix(ORTHO), np.diag(ORTHO),
                               atol=1e-9)


# --------------------------------------------------------------------------- #
# s10_validate: what aborts and what only warns                               #
# --------------------------------------------------------------------------- #
def _two(names, inside=False, gap=1.0, heavy=(True, True), held=None):
    # two atoms `gap` A apart through the x face (or inside the cell)
    xyz = (np.array([[10.0, 10.0, 10.0], [10.0 + gap, 10.0, 10.0]]) if inside
           else np.array([[gap / 2, 10.0, 10.0], [40.0 - gap / 2, 10.0, 10.0]]))
    from molechestra import s10_validate
    return s10_validate.split_overlaps(xyz, [], list(heavy), names,
                                       list(ORTHO) + [90.0] * 3, held=held)


def test_f540_split_water_water_through_the_face_is_solvent_only():
    assert [x[3:] for x in _two(["WAT", "WAT"])] == [(True, True)]
    assert [x[3:] for x in _two(["WAT", "Na+"])] == [(True, True)]


def test_f540_split_solute_through_the_face_is_judged():
    assert [x[3:] for x in _two(["LYS", "WAT"])] == [(True, False)]
    assert [x[3:] for x in _two(["LIG", "ALA"])] == [(True, False)]


def test_f540_split_inside_the_cell_is_judged_as_before():
    assert [x[3:] for x in _two(["WAT", "WAT"], inside=True)] == [
        (False, False)]


def test_f540_split_solvent_below_the_general_cutoff_is_judged():
    # below 0.7 A the minimisation can fuse them instead of separating them
    assert [x[3:] for x in _two(["WAT", "WAT"], gap=0.5)] == [(True, False)]


def test_f540_split_solvent_pair_with_a_hydrogen_is_judged():
    got = _two(["WAT", "WAT"], gap=0.6, heavy=(True, False))
    assert [x[3:] for x in got] == [(True, False)]


def test_f540_split_crystal_water_through_the_face_is_judged():
    # a kept crystal water has its O restrained in the minimisation (F383)
    got = _two(["WAT", "WAT"], held=[True, False])
    assert [x[3:] for x in got] == [(True, False)]


def test_f540_split_pair_that_also_overlaps_inside_is_not_an_edge_pair():
    from molechestra import s10_validate
    # two atoms that overlap INSIDE the cell next to a face: an inside
    # overlap is judged as before, never as an edge pair
    xyz = np.array([[0.2, 10.0, 10.0], [1.4, 10.0, 10.0]])
    got = s10_validate.split_overlaps(xyz, [], [True, True], ["WAT", "WAT"],
                                      list(ORTHO) + [90.0] * 3)
    assert [x[3:] for x in got] == [(False, False)]


def test_f540_split_without_box_is_the_old_check():
    from molechestra import s10_validate
    xyz = np.array([[0.5, 10.0, 10.0], [39.5, 10.0, 10.0]])
    assert s10_validate.split_overlaps(xyz, [], [True, True],
                                       ["WAT", "WAT"], None) == []


def _scan(geo, monkeypatch):
    import argparse
    from types import SimpleNamespace

    from molechestra import s10_validate
    monkeypatch.setattr(s10_validate, "_protein_geometry",
                        lambda *a, **k: geo)
    return s10_validate, SimpleNamespace(
        prmtop=None, inpcrd=None, tags={}, top=None, report={},
        a=argparse.Namespace())


def _geo(**kw):
    g = {"d": [], "cis": [], "estereo": [], "metilos": [], "solapes": [],
         "solapes_entre_lipidos": 0, "solapes_por_el_borde": 0,
         "solapes_solvente_borde": []}
    g.update(kw)
    return g


def test_f540_solvent_through_the_face_warns_and_does_not_abort(
        monkeypatch, caplog):
    v, s = _scan(_geo(solapes_solvente_borde=[
        ("WAT 812@O", "WAT 3001@O", 1.39)]), monkeypatch)
    with caplog.at_level("WARNING"):
        assert v._check_geometry(s) == []
    assert "THROUGH a face" in caplog.text and "1.39" in caplog.text


def test_f540_solute_through_the_face_aborts_and_says_so(monkeypatch):
    v, s = _scan(_geo(solapes=[("LYS 12@NZ", "WAT 3001@O", 1.10)],
                      solapes_por_el_borde=1), monkeypatch)
    bad = v._check_geometry(s)
    assert len(bad) == 1
    assert "1 of them through a face of the box" in bad[0]
