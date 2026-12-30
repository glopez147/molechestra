"""F680: the diagnostic that separates the two candidate mechanisms of F640
(ddCOSMO energy of the fe3s4-red density that does not settle with lmax):
(i) electron density of the Becke cell of atom j that lies OUTSIDE sphere j,
weighted by (|x - x_j| / r_j)^l in the ddCOSMO psi (Stamm et al., IJQC 2019,
eqs. 18-20; ddX `ddx_scaled_ylm`), against (ii) a solute quadrature too coarse
for l 12-13.

The QM runs on the GPU station; these tests fix the geometry of the masks (which
points count as outside their own sphere and outside the union) and the
weights of the moments, whose error would change the reported numbers.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "fes_mcpb"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# two spheres of radius 2 at x = 0 and x = 3 (bohr): they overlap in 1 < x < 2
CENTRES = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
RADII = np.array([2.0, 2.0])
# points of the cell of atom 0: inside its sphere; outside its own sphere but
# inside sphere 1; outside both; and far out on the other side
POINTS = np.array([[1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 3.0, 0.0],
                   [-4.0, 0.0, 0.0]])
PARENT = np.array([0, 0, 0, 0])


def test_f680_masks_split_outside_own_sphere_from_outside_the_union():
    esc = _load("f680_ddx_escaped_charge")
    ratio = esc.own_ratio(POINTS, PARENT, CENTRES, RADII)
    assert ratio == pytest.approx([0.5, 1.25, 1.5, 2.0])
    assert esc.outside_union(POINTS, CENTRES, RADII).tolist() == [
        False, False, True, True]
    # the second point escapes its own sphere but sits inside sphere 1: it
    # counts for mechanism (i) (it is weighted (d/r_0)^l) and not as charge
    # outside the cavity
    assert (ratio > 1).tolist() == [False, True, True, True]


def test_f680_charge_report_counts_electrons_per_sphere_and_the_l_moments():
    esc = _load("f680_ddx_escaped_charge")
    w_rho = np.array([1.0, 0.1, 0.01, 0.001])
    rep = esc.charge_report(POINTS, PARENT, w_rho, CENTRES, RADII,
                            ls=(0, 12), labels=["Fe", "S"])
    assert rep["n_electrons"] == pytest.approx(1.111)
    assert rep["outside_own"] == pytest.approx(0.111)
    assert rep["outside_union"] == pytest.approx(0.011)
    assert rep["per_sphere_outside_own"] == {"1Fe": pytest.approx(0.111),
                                             "2S": 0.0}
    # moment of order l: sum of w rho (d/r)^l, split inside / outside the own
    # sphere; at l = 0 it is just the charge, at l = 12 the far points win
    m0, m12 = rep["moments"]["0"], rep["moments"]["12"]
    assert m0["inside"] == pytest.approx(1.0)
    assert m0["outside"] == pytest.approx(0.111)
    assert m12["inside"] == pytest.approx(0.5 ** 12)
    out12 = 0.1 * 1.25 ** 12 + 0.01 * 1.5 ** 12 + 0.001 * 2.0 ** 12
    assert m12["outside"] == pytest.approx(out12)
    assert m12["frac_outside"] == pytest.approx(out12 / (out12 + 0.5 ** 12))


def test_f680_psi_masks_zero_only_the_escaped_points():
    esc = _load("f680_ddx_escaped_charge")
    ratio = esc.own_ratio(POINTS, PARENT, CENTRES, RADII)
    union = esc.outside_union(POINTS, CENTRES, RADII)
    assert esc.point_mask("none", ratio, union).tolist() == [1, 1, 1, 1]
    assert esc.point_mask("own", ratio, union).tolist() == [1, 0, 0, 0]
    assert esc.point_mask("union", ratio, union).tolist() == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        esc.point_mask("half", ratio, union)


def test_f680_eq18_reassigns_escaped_points_to_a_sphere_that_holds_them():
    # Stamm et al. 2019 eqs. 16-18: E_s integrates rho W over the cavity only,
    # with W_j used INSIDE Omega_j; a point of cell 0 that escaped sphere 0 but
    # lies in sphere 1 goes to sphere 1 (ratio < 1 there), a point outside
    # every sphere is dropped (-1)
    esc = _load("f680_ddx_escaped_charge")
    target = esc.eq18_sphere(POINTS, PARENT, CENTRES, RADII)
    assert target.tolist() == [0, 1, -1, -1]
    # among several holders, the one where the point is deepest (min d/r)
    centres = np.array([[0.0, 0, 0], [2.0, 0, 0], [3.5, 0, 0]])
    radii = np.array([1.0, 2.0, 2.0])
    pts = np.array([[2.4, 0, 0]])
    assert esc.eq18_sphere(pts, np.array([0]), centres, radii).tolist() == [1]


def test_f680_quadrature_and_case_lists_parse():
    esc = _load("f680_ddx_escaped_charge")
    assert esc.parse_quads("35x110,75x302") == [(35, 110), (75, 302)]
    assert esc.parse_ints("6,8,10") == [6, 8, 10]
    assert esc.parse_floats("1.1,1.2") == [1.1, 1.2]


def test_f680_r12_discretisation_variants_change_only_what_they_test():
    # branch (a) of the project decision (2026-12-10): UFF x 1.2 and the drift
    # of the charges with lmax and the solute quadrature as their uncertainty
    pcm = _load("f341_pcm_esp")
    r12 = pcm.ddx_options("ddx_eps4_r12")

    def changed(name):
        v = pcm.ddx_options(name)
        return {k: v[k] for k in v if v[k] != r12[k]}

    # Stamm et al., IJQC 2019, 119, e25669, Table 1: QM default lmax 10, 302
    assert changed("ddx_eps4_r12_l10") == {"ddx_lmax": 10}
    # Nottoli et al., JPCB 2022: lmax 12 with 2030 points (F640)
    assert changed("ddx_eps4_r12_l12") == {"ddx_lmax": 12, "ddx_n_lebedev": 2030}
    # solute quadrature of the F640 scan; the cavity grid goes above it
    # (Psi4 manual: DDX_N_LEBEDEV higher than DDX_SOLUTE_SPHERICAL_POINTS)
    q = changed("ddx_eps4_r12_q75")
    assert q == {"ddx_solute_radial_points": 75,
                 "ddx_solute_spherical_points": 302, "ddx_n_lebedev": 590}
    for name in ("ddx_eps4_r12_l10", "ddx_eps4_r12_l12", "ddx_eps4_r12_q75"):
        o = pcm.ddx_options(name)
        assert o["ddx_radii_scaling"] == 1.2
        assert o["ddx_n_lebedev"] > o["ddx_solute_spherical_points"]
