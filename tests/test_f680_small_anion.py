"""F680 R3 (ANALISIS, F680 (d)): the arbiter of the ddCOSMO solute operator is
a small anion where PCMSolver's C-PCM still passes its own checks. The SCF runs
on the shared workstation; what is fixed here is the numpy piece whose error would silently
change the charges reported, and the cavity shared by the three models.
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


def test_f680_mk_charges_recover_the_charges_that_made_the_esp():
    # the fit is exact when the ESP IS a sum of point charges at the nuclei
    sa = _load("f680_small_anion")
    rng = np.random.default_rng(42)
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.35], [1.2, 0.3, -0.4]])
    pts = xyz.mean(axis=0) + rng.normal(scale=3.0, size=(400, 3))
    pts = pts[np.linalg.norm(pts[:, None, :] - xyz[None, :, :],
                             axis=2).min(axis=1) > 2.0]
    q = np.array([-0.8, 0.3, -0.5])
    bohr = sa.BOHR
    esp = ((q / np.linalg.norm(pts[:, None, :] / bohr - xyz[None, :, :] / bohr,
                               axis=2)).sum(axis=1))
    got = sa.mk_charges(xyz, pts, esp, q.sum())
    assert got == pytest.approx(q, abs=1e-8)


def test_f680_mk_charges_keep_the_total_charge():
    sa = _load("f680_small_anion")
    rng = np.random.default_rng(7)
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.35]])
    pts = rng.normal(scale=4.0, size=(300, 3))
    pts = pts[np.linalg.norm(pts[:, None, :] - xyz[None, :, :],
                             axis=2).min(axis=1) > 2.0]
    q = sa.mk_charges(xyz, pts, rng.normal(size=len(pts)), -1.0)
    assert float(q.sum()) == pytest.approx(-1.0, abs=1e-10)


def test_f680_cpcm_explicit_cavity_is_the_ddx_cavity():
    # the arbiter only counts at EQUAL radii: the C-PCM input carries ddX's own
    # spheres, so the three models differ in the operator and nothing else
    sa = _load("f680_small_anion")
    centres = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.35]])
    radii = np.array([2.2045, 1.4430])
    text = sa.cpcm_explicit_input(centres, radii, 4.0)
    assert "Mode = Explicit" in text and "RadiiSet" not in text
    assert "SolverType = CPCM" in text and "Units = Angstrom" in text
    body = text.split("Spheres = [", 1)[1].split("]", 1)[0]
    got = np.array([[float(x) for x in row.split(",") if x.strip()]
                    for row in body.strip().split("\n")])
    assert got[:, :3] == pytest.approx(centres)
    assert got[:, 3] == pytest.approx(radii)


def test_f680_small_anion_ddx_options_differ_only_in_the_operator():
    sa = _load("f680_small_anion")
    pcm = _load("f341_pcm_esp")
    o = sa.ddx_options(pcm, 1.1, 4.0)
    assert o["ddx"] is True and o["ddx_model"] == "cosmo"
    assert o["ddx_lmax"] == 10 and o["ddx_n_lebedev"] == 590
    assert o["ddx_radii_scaling"] == 1.1 and o["ddx_solvent_epsilon"] == 4.0
    # same options at every scaling but the scaling itself
    o12 = sa.ddx_options(pcm, 1.2, 4.0)
    assert {k: o12[k] for k in o12 if o12[k] != o[k]} == {
        "ddx_radii_scaling": 1.2}
