"""F680 (d): ddCOSMO energy and Fock operator with the cavity-restricted
integration of Stamm et al., Int. J. Quantum Chem. 2019, 119, e25669, eqs.
16 and 18 (tools/fes_mcpb/f680_ddx_eq18.py), instead of Psi4 1.11's
integration over the whole Becke cell (eqs. 19-20), whose (d/r_j)^l weight of
the escaped charge makes the series in lmax diverge (F680, part b).

The SCF runs on the GPU station or the shared workstation; these tests fix the
two numpy pieces whose error would silently change the energy or break its
variational consistency: the psi assembled per target sphere and the Fock
weights eta.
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


def _case():
    rng = np.random.default_rng(42)
    Y = rng.normal(size=(6, 4))          # 6 points, (lmax+1)^2 = 4
    tgt = np.array([0, 0, 1, -1, 2, 1])   # point 3 lies outside the cavity
    wr = rng.normal(size=6)               # w * rho
    x = rng.normal(size=(4, 3))           # ddCOSMO solution, 3 spheres
    return Y, tgt, wr, x


def test_f680_eq18_psi_goes_to_the_target_sphere_and_drops_the_outside():
    eq = _load("f680_ddx_eq18")
    Y, tgt, wr, _ = _case()
    psi = eq.eq18_psi(Y, tgt, wr, 3)
    assert psi.shape == (4, 3)
    # electrons enter psi with a minus sign (Psi4's dd_density_integral)
    assert psi[:, 0] == pytest.approx(-(Y[0] * wr[0] + Y[1] * wr[1]))
    assert psi[:, 1] == pytest.approx(-(Y[2] * wr[2] + Y[5] * wr[5]))
    assert psi[:, 2] == pytest.approx(-Y[4] * wr[4])
    # the point outside every sphere contributes nowhere
    wr2 = wr.copy()
    wr2[3] += 10.0
    assert eq.eq18_psi(Y, tgt, wr2, 3) == pytest.approx(psi)


def test_f680_eq18_eta_is_the_adjoint_of_psi():
    # variational consistency of the Fock term: <x, psi(wr)> = -sum_p wr_p eta_p
    # for every wr, i.e. eta is d<x, psi>/d(w rho) up to the sign Psi4 uses
    eq = _load("f680_ddx_eq18")
    Y, tgt, wr, x = _case()
    eta = eq.eq18_eta(Y, tgt, x)
    assert eta[3] == 0.0
    assert eta[2] == pytest.approx(Y[2] @ x[:, 1])
    lhs = float((x * eq.eq18_psi(Y, tgt, wr, 3)).sum())
    assert lhs == pytest.approx(-float(wr @ eta))


def test_f680_eq18_variants_change_only_lmax_over_one_base():
    pcm = _load("f341_pcm_esp")
    base = pcm.ddx_options("ddx_eps4_eq18_l10")
    assert pcm.is_eq18("ddx_eps4_eq18_l10") and not pcm.is_eq18("ddx_eps4")
    # the radii adopted in F610 (UFF x 1.1); cavity grid above the solute grid
    assert base["ddx_radii_scaling"] == 1.1
    assert base["ddx_n_lebedev"] > base["ddx_solute_spherical_points"]
    for name, lmax in (("ddx_eps4_eq18_l8", 8), ("ddx_eps4_eq18_l12", 12)):
        o = pcm.ddx_options(name)
        assert {k: o[k] for k in o if o[k] != base[k]} == {"ddx_lmax": lmax}
    q = pcm.ddx_options("ddx_eps4_eq18_l10_q75")
    assert {k: q[k] for k in q if q[k] != base[k]} == {
        "ddx_solute_radial_points": 75, "ddx_solute_spherical_points": 302}


def test_f680_eq18_radii_variant_changes_only_the_scaling():
    # radii sensitivity is declared as model uncertainty (F610 decision),
    # measured with the eq18 operator at the adopted lmax 10
    pcm = _load("f341_pcm_esp")
    base = pcm.ddx_options("ddx_eps4_eq18_l10")
    r12 = pcm.ddx_options("ddx_eps4_eq18_l10_r12")
    assert pcm.is_eq18("ddx_eps4_eq18_l10_r12")
    assert {k: r12[k] for k in r12 if r12[k] != base[k]} == {
        "ddx_radii_scaling": 1.2}


def test_f681_ddx_variants_never_switch_pcm_on():
    # F681: hooking eq18 left the PCM branch as the `elif` of `is_eq18`, so
    # every non-eq18 ddX variant got pcm=True on top of ddx=True
    pcm = _load("f341_pcm_esp")
    for v in ("ddx_eps4", "ddx_eps4_r12", "ddx_eps4_r12_l12",
              "ddx_eps4_eq18_l10"):
        o = pcm.solvent_options(v)
        assert o["ddx"] is True and "pcm" not in o, v
    assert pcm.solvent_options("eps4") == {"pcm": True,
                                           "pcm_scf_type": "total"}
    assert pcm.solvent_options("gas") == {}


def test_f680_eq18_q99_variant_moves_the_solute_quadrature():
    # revisor R2: the quadrature bound cannot rest on 35/110 -> 75/302 only;
    # 99/590 needs the cavity grid above it (Psi4 manual), 974 points
    pcm = _load("f341_pcm_esp")
    base = pcm.ddx_options("ddx_eps4_eq18_l10")
    q = pcm.ddx_options("ddx_eps4_eq18_l10_q99")
    assert {k: q[k] for k in q if q[k] != base[k]} == {
        "ddx_solute_radial_points": 99, "ddx_solute_spherical_points": 590,
        "ddx_n_lebedev": 974}
    assert q["ddx_n_lebedev"] > q["ddx_solute_spherical_points"]


def test_f680e_cavity_974_variants_move_one_knob_each():
    # revisor R2 (2026-12-16): `_q99` moves the solute quadrature AND the
    # cavity grid, so it does not bound either on its own. These two share the
    # cavity of 974 points and differ only in the solute quadrature.
    pcm = _load("f341_pcm_esp")
    base = pcm.ddx_options("ddx_eps4_eq18_l10")
    cav = pcm.ddx_options("ddx_eps4_eq18_l10_q35_cav974")
    assert pcm.is_eq18("ddx_eps4_eq18_l10_q35_cav974")
    # only the cavity grid moves against the adopted configuration
    assert {k: cav[k] for k in cav if cav[k] != base[k]} == {
        "ddx_n_lebedev": 974}
    q150 = pcm.ddx_options("ddx_eps4_eq18_l10_q150_cav974")
    assert pcm.is_eq18("ddx_eps4_eq18_l10_q150_cav974")
    assert {k: q150[k] for k in q150 if q150[k] != cav[k]} == {
        "ddx_solute_radial_points": 150, "ddx_solute_spherical_points": 974}
    # the cavity grid must not be below the solute grid (Psi4 1.11 manual)
    for o in (cav, q150):
        assert o["ddx_n_lebedev"] >= o["ddx_solute_spherical_points"]


def test_f680e_r13_variant_changes_only_the_scaling():
    # radii sensitivity with a third point: with 1.1 and 1.2 alone it is not
    # known whether the dependence is monotonic (F680 (d) cosecha)
    pcm = _load("f341_pcm_esp")
    base = pcm.ddx_options("ddx_eps4_eq18_l10")
    r13 = pcm.ddx_options("ddx_eps4_eq18_l10_r13")
    assert pcm.is_eq18("ddx_eps4_eq18_l10_r13")
    assert {k: r13[k] for k in r13 if r13[k] != base[k]} == {
        "ddx_radii_scaling": 1.3}
