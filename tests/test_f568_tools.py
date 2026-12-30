"""F568: the numeric pieces of the campaign tools (tools/f568)."""
import importlib.util
import math
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools" / "f568"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_f568_union_area_of_one_disc_is_pi_r2():
    pytest.importorskip("numpy")
    pa = _load("protein_area")
    a = pa.union_area([(0.0, 0.0)], [1.7])
    assert a == pytest.approx(math.pi * 1.7 ** 2, rel=0.02)


def test_f568_union_area_counts_overlap_once():
    pytest.importorskip("numpy")
    pa = _load("protein_area")
    one = pa.union_area([(0.0, 0.0)], [1.5])
    same = pa.union_area([(0.0, 0.0), (0.0, 0.0)], [1.5, 1.5])
    apart = pa.union_area([(0.0, 0.0), (10.0, 0.0)], [1.5, 1.5])
    assert same == pytest.approx(one)
    assert apart == pytest.approx(2 * one)


def test_f568_bondi_radii_are_the_published_ones():
    pa = _load("protein_area")
    assert pa.BONDI == {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 16: 1.80}


def test_f568_area_balance_recovers_a_known_count():
    sa = _load("sa_counts")
    # 100 molecules of 60 A^2 below + 500 A^2 of protein; 50 A^2 per molecule
    # above + 300 A^2 of protein -> (6000 + 500 - 300) / 50 = 124
    n, sig = sa.n_upper(50.0, 0.0, 60.0, 0.0, 100, 300.0, 0.0, 500.0, 0.0)
    assert n == pytest.approx(124.0)
    assert sig == pytest.approx(0.0)
    n, sig = sa.n_upper(50.0, 0.5, 60.0, 0.5, 100, 300.0, 10.0, 500.0, 10.0)
    assert sig > 0


def test_f568_ap_of_each_leaflet_follows_the_packing_side():
    """packmol-memgen packs the FIRST '//' group in the LOWER half (F526), and
    protein_area.py calls z > 0 'upper': the adjusted leaflet (first group,
    PC/CHL) takes the 'lower' A_p, the fixed one (second group) the 'upper'.
    The revisor-cientifico found them crossed (2026-12-08)."""
    sa = _load("sa_counts")
    ap = {"upper": {"mean": 717.0, "sem": 8.0},
          "lower": {"mean": 478.0, "sem": 4.0}}
    adj, fixed = sa.ap_by_leaflet(ap)
    assert adj == (478.0, 4.0)
    assert fixed == (717.0, 8.0)


def test_f810_long_ap_moves_the_sa_count_below_the_one_used():
    """F810: the SA count of the campaign (133 in PC/CHL) came from the A_p of
    another packing (sys_lo12n200, 2 ns, 717/486 A^2; the protein orientation
    differs, F811). With the A_p of the three SA replicas
    (fixed z > 0 leaflet 456.4 +- 26.6, adjusted z < 0 leaflet 581.6 +- 23.9,
    mean +- sem, n = 3) the same balance gives 126, ~2.5 sigma below 133."""
    sa = _load("sa_counts")
    short, _ = sa.n_upper(53.28, 0.48, 57.43, 1.11, 119, 486.4, 4.5, 717.2, 7.7)
    long_, sig = sa.n_upper(53.28, 0.48, 57.43, 1.11, 119,
                            581.647, 23.901, 456.387, 26.602)
    assert round(short) == 133
    assert round(long_) == 126
    assert (short - long_) / sig > 2.0


@pytest.mark.parametrize("n,ratio,exp", [(125, [4, 1], [100, 25]),
                                         (131, [4, 1], [105, 26]),
                                         (119, [2, 1, 1], [59, 30, 30])])
def test_f568_split_keeps_the_total_and_the_ratio(n, ratio, exp):
    sa = _load("sa_counts")
    got = sa.split(n, ratio)
    assert sum(got) == n
    assert got == exp


def _rot(ax, ay, az):
    np = pytest.importorskip("numpy")
    cx, sx, cy, sy, cz, sz = (math.cos(ax), math.sin(ax), math.cos(ay),
                              math.sin(ay), math.cos(az), math.sin(az))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def test_f568_freeze_orientation_recovers_a_rigid_move():
    np = pytest.importorskip("numpy")
    fo = _load("freeze_orientation")
    rng = np.random.default_rng(42)
    p = rng.normal(scale=10.0, size=(60, 3))
    r = _rot(2.83, 2.24, 0.4)
    t = np.array([5.0, -3.0, 12.0])
    q = p @ r.T + t
    r2, t2, rmsd = fo.kabsch(p, q)
    assert rmsd < 1e-9
    assert np.allclose(r2, r) and np.allclose(t2, t)
    assert fo.rotation_angle(np.eye(3)) == pytest.approx(0.0)


def test_f568_translation_only_rmsd_is_zero_for_a_shift_and_not_for_a_turn():
    np = pytest.importorskip("numpy")
    fo = _load("freeze_orientation")
    rng = np.random.default_rng(42)
    p = rng.normal(scale=10.0, size=(40, 3))
    assert fo.translation_only_rmsd(p, p + [1.0, 2.0, -7.0]) < 1e-12
    assert fo.translation_only_rmsd(p, p @ _rot(0, 0, 0.1).T) > 0.5


def test_f568_freeze_orientation_moves_only_the_cif_coordinates(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("gemmi")
    fo = _load("freeze_orientation")
    cif = tmp_path / "in.cif"
    cif.write_text(
        "data_X\n_entry.id X\nloop_\n_atom_site.group_PDB\n_atom_site.id\n"
        "_atom_site.label_atom_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        "ATOM 1 N 1.000 2.000 3.000 10.0\nATOM 2 CA -4.000 0.500 2.250 11.0\n")
    r, t = _rot(0.3, -1.1, 2.0), np.array([1.5, 0.0, -2.0])
    out = tmp_path / "out.cif"
    assert fo.apply_to_cif(cif, out, r, t) == 2
    import gemmi
    tab = gemmi.cif.read(str(out)).sole_block().find(
        "_atom_site.", ["Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv", "id"])
    got = np.array([[float(row[k]) for k in range(3)] for row in tab])
    exp = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 2.25]]) @ r.T + t
    assert np.allclose(got, exp, atol=6e-4)
    assert [row[3] for row in tab] == ["10.0", "11.0"]
    assert [row[4] for row in tab] == ["1", "2"]


def test_f811_nterm_side_centre_is_not_moved_by_the_phosphate_counts(tmp_path):
    """Centre = midpoint of the two P31 planes: with 3 P at +20 and 1 at -20 it is 0, not +10."""
    ns = _load("nterm_side")
    fmt = "ATOM  {:5d} {:<4s} {:>3s} {}{:4d}    {:8.3f}{:8.3f}{:8.3f}\n"
    pdb = tmp_path / "b.pdb"
    pdb.write_text("".join(
        [fmt.format(i, " P31", "PC", "L", i, 0, 0, z) for i, z in enumerate((20, 20, 20, -20), 1)]
        + [fmt.format(5, " CA", "ALA", "A", 1, 0, 0, -12.0), fmt.format(6, " CA", "ALA", "A", 2, 0, 0, 13.0)]))
    r = ns.depths(pdb)
    assert r["mid"] == pytest.approx(0.0)
    assert r["chains"]["A"] == [(1, pytest.approx(-12.0)), (2, pytest.approx(13.0))]
