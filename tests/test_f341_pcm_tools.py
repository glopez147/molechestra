"""F341: the tools that measured how much the RESP charges of the Fe-S
packages move when the ESP is computed in a continuum dielectric
(tools/fes_mcpb/f341_pcm_esp.py, tools/fes_mcpb/f341_compare.py).

The QM itself runs on the GPU station and is not reproduced here; these tests fix
the two pieces whose error would change the reported number silently: which
atoms count as fixed in the RESP input, and what PCMSolver input each variant
writes (eps 4.0 from Carvalho & Swart 2014, same cavity for every variant).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "fes_mcpb"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# the constraint block exactly as MCPB.py writes it in resp2.in (copied from
# the fe3s4-red run): a cap group of 6 summing to 0, then fixed backbone atoms
RESP_TAIL = """    6   0.00000
    1    1    1    2    1    3    1    4    1    5    1    6
    1  -0.41570
    1    7
    1  -0.03510
    1    9
    1   0.59730
    1   15
    1  -0.56790
    1   16

"""


def test_f341_compare_reads_only_single_atom_constraints_as_fixed(tmp_path):
    cmp = _load("f341_compare")
    f = tmp_path / "resp2.in"
    f.write_text("header\n &cntrl\n &end\n    1.0\ntitle\n   -3   20\n"
                 + "    1    0\n" * 20 + "\n" + RESP_TAIL)
    # the cap group (6 atoms summing to 0) is NOT a fixed charge
    assert cmp.fixed_atoms(f, 20) == {7, 9, 15, 16}


def _pdb_line(serial, name, resn, resi, x):
    return (f"ATOM  {serial:5d} {name:<4s} {resn:3s} A{resi:4d}    "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00")


def test_f341_compare_excludes_caps_and_fixed_atoms_from_the_rms(tmp_path,
                                                                 capsys):
    cmp = _load("f341_compare")
    run, out = tmp_path / "run", tmp_path / "out"
    run.mkdir()
    # x coordinate: the HA sits next to the CA, so it joins its united atom
    atoms = [("CH3", "ACE", 7, 0.0), ("N", "CYM", 8, 5.0),
             ("CA", "CYM", 8, 10.0), ("SG", "CYM", 8, 15.0),
             ("FE", "FE", 107, 20.0), ("S", "SUL", 110, 25.0),
             ("HA", "CYM", 8, 11.0)]
    (run / "SITE_large.pdb").write_text(
        "\n".join(_pdb_line(i + 1, *a) for i, a in enumerate(atoms)) + "\n")
    (run / "resp2.in").write_text("    1  -0.41570\n    1    2\n")
    q0 = [0.10, -0.4157, 0.00, -0.50, 0.60, -0.80, 0.10]
    q1 = [0.90, -0.4157, 0.03, -0.54, 0.70, -0.80, 0.05]   # the cap moves
    (run / "resp2.chg").write_text(" ".join(map(str, q0)))
    (out / "eps4" / "resp").mkdir(parents=True)
    (out / "eps4" / "resp" / "resp2.chg").write_text(" ".join(map(str, q1)))
    cmp.main(str(run), str(out), ["eps4"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["n_package_atoms"] == 6 and rep["n_free"] == 5
    r = rep["eps4"]
    # free package atoms: CA +0.03, SG -0.04, FE +0.10, S 0, HA -0.05
    expected = ((0.03 ** 2 + 0.04 ** 2 + 0.10 ** 2 + 0.05 ** 2) / 5) ** 0.5
    assert abs(r["rms_free"] - expected) < 1e-9
    assert r["atom_max"] == "FE107"
    # united atoms: the fixed N alone is left out; CA+HA = -0.02
    assert rep["n_united_compared"] == 4
    assert abs(r["per_united"]["CA8"] - (-0.02)) < 1e-9
    expected_u = ((0.02 ** 2 + 0.04 ** 2 + 0.10 ** 2) / 4) ** 0.5
    assert abs(r["rms_united"] - expected_u) < 1e-9
    assert abs(r["groups"]["CYM8"]["delta"] - (-0.06)) < 1e-9
    assert abs(r["groups"]["cluster"]["delta"] - 0.10) < 1e-9
    # first sphere as in PROJECT 12.24: Fe + its SG = +0.10 - 0.04
    assert rep["n_united_free_heavy"] == 4
    assert abs(r["fe_plus_sg_delta"]["FE107+SG8"] - 0.06) < 1e-9


def test_f341_pcm_variants_share_the_cavity_and_differ_only_in_the_medium():
    pcm = _load("f341_pcm_esp")
    eps4, water = pcm.pcm_input("eps4"), pcm.pcm_input("water")
    # eps of the source (Carvalho & Swart 2014, p. 614: COSMO, eps 4.0)
    assert "Eps = 4.0" in eps4 and "SolverType = CPCM" in eps4
    # the probe of the explicit medium is PCMSolver's own for Water
    assert "ProbeRadius = 1.385" in eps4
    cav = [ln for ln in eps4.split("Cavity")[1].splitlines()]
    assert cav == [ln for ln in water.split("Cavity")[1].splitlines()]
    assert "Area = 0.3" in eps4 and "Area = 0.1" in pcm.pcm_input("eps4_fine")


def test_f516_ddx_variants_are_cosmo_eps4_and_differ_only_in_what_they_test():
    pcm = _load("f341_pcm_esp")
    base = pcm.ddx_options("ddx_eps4")
    # COSMO with the eps of the source; Psi4's documented defaults written out
    assert base["ddx"] is True and base["ddx_model"] == "cosmo"
    assert base["ddx_solvent_epsilon"] == 4.0
    assert (base["ddx_radii_set"], base["ddx_radii_scaling"]) == ("uff", 1.1)
    assert (base["ddx_lmax"], base["ddx_n_lebedev"]) == (9, 302)
    assert (base["ddx_eta"], base["ddx_solute_radial_points"],
            base["ddx_solute_spherical_points"]) == (0.1, 35, 110)
    assert "pcm" not in base
    # the discretisation check changes only lmax / Lebedev
    fine = pcm.ddx_options("ddx_eps4_fine")
    assert {k for k in base if base[k] != fine[k]} == {"ddx_lmax",
                                                       "ddx_n_lebedev"}
    assert fine["ddx_n_lebedev"] > base["ddx_n_lebedev"]
    # the radii check changes only the scaling, to F341's PCMSolver 1.2
    r12 = pcm.ddx_options("ddx_eps4_r12")
    assert {k for k in base if base[k] != r12[k]} == {"ddx_radii_scaling"}
    assert r12["ddx_radii_scaling"] == 1.2
    with pytest.raises(SystemExit):
        pcm.ddx_options("eps4")
    assert pcm.is_ddx("ddx_eps4_fine") and not pcm.is_ddx("eps4")


def test_f640_ddx_l12_is_the_sourced_fine_discretisation():
    # Nottoli et al., J. Phys. Chem. B 2022, 126, 8827: lmax 12 for ~1 per
    # mille, every lmax run with 2030 Lebedev points; only those two change
    pcm = _load("f341_pcm_esp")
    base = pcm.ddx_options("ddx_eps4")
    l12 = pcm.ddx_options("ddx_eps4_l12")
    assert {k for k in base if base[k] != l12[k]} == {"ddx_lmax",
                                                      "ddx_n_lebedev"}
    assert (l12["ddx_lmax"], l12["ddx_n_lebedev"]) == (12, 2030)
    # Psi4 manual: DDX_N_LEBEDEV higher than DDX_SOLUTE_SPHERICAL_POINTS
    assert l12["ddx_n_lebedev"] > l12["ddx_solute_spherical_points"]


def test_f516_pcmsolver_collocation_matrix_flags_the_indefinite_pairs():
    chk = _load("f516_cavity_check")
    np = pytest.importorskip("numpy")
    # two tesserae of 0.04 bohr^2 whose centres are 0.04 bohr apart (the
    # H57/S70 pair of the fe3s4-red cavity): 1/d = 25 > 1.07 sqrt(4pi/0.04)
    centres = np.array([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [5.0, 0.0, 0.0]])
    areas = np.array([0.04, 0.04, 0.5])
    S = chk.collocation_matrix(centres, areas)
    assert abs(S[0, 0] - 1.07 * np.sqrt(4 * np.pi / 0.04)) < 1e-12
    assert abs(S[0, 1] - 25.0) < 1e-9
    assert chk.indefinite_pairs(S).tolist() == [[0, 1]]
    assert np.linalg.eigvalsh(S)[0] < 0
    # Eigen's LLT: a positive-definite S solves exactly; the indefinite one
    # fails at the second pivot and still returns a (wrong) vector, which is
    # what PCMSolver's C-PCM turned into the -299.6 of F341
    v = np.array([1.0, 2.0, 3.0])
    spd = S.copy()
    spd[0, 1] = spd[1, 0] = 1.0
    x, fail = chk.eigen_llt_solve(spd, v)
    assert fail == -1 and np.allclose(x, np.linalg.solve(spd, v))
    x, fail = chk.eigen_llt_solve(S, v)
    assert fail == 1 and not np.allclose(x, np.linalg.solve(S, v))
    # blocked path (n >= 32) agrees with numpy on a positive-definite matrix
    rng = np.random.default_rng(42)
    m = rng.normal(size=(70, 70))
    big = m @ m.T + 70 * np.eye(70)
    b = rng.normal(size=70)
    x, fail = chk.eigen_llt_solve(big, b)
    assert fail == -1 and np.allclose(x, np.linalg.solve(big, b))
    # Gauss estimate of PCMSolver (Molecule.cpp, GaussEstimate), C-PCM
    assert chk.gauss_estimate([26.0, 16.0], 4.0) == -42.0 * 3.0 / 4.0


def test_f640_convergence_criteria_compare_like_with_like(tmp_path):
    np = pytest.importorskip("numpy")
    conv = _load("f640_ddx_convergence")
    out = tmp_path / "resp2.out"
    out.write_text("  The std err of estimate (sqrt(chipot/N))               0.00298\n"
                   "  ESP relative RMS (SQRT(chipot/ssvpot))                 0.01262\n")
    fit = conv.resp_fit_stats(out)
    assert fit == {"std_err_au": 0.00298, "rrms": 0.01262}
    xyz = np.arange(12.0).reshape(4, 3)
    base = np.column_stack([[0.1, -0.2, 0.3, -0.4], xyz])
    fine = base.copy()
    fine[:, 0] += [0.001, -0.001, 0.001, -0.001]
    r = conv.esp_criterion(base, fine, fit)
    assert r["rms_desp_au"] == pytest.approx(0.001)
    assert r["ratio_abs"] == pytest.approx(0.001 / 0.00298)
    assert r["rel_rms_desp"] == pytest.approx(0.002 / np.sqrt(0.30))
    moved = fine.copy()
    moved[0, 1] += 0.1
    with pytest.raises(SystemExit):
        conv.esp_criterion(base, moved, fit)
    # charges: differences BASE -> FINE (not against gas), shifts of F341
    rb = {"per_atom": {"SG1": [-0.5, -0.6], "CB1": [0.0, 0.1]},
          "fe": {"FE9": [0.8, 0.85]}, "fe_plus_sg_delta": {"FE9+SG1": 0.2}}
    rf = {"per_atom": {"SG1": [-0.5, -0.62], "CB1": [0.0, 0.15]},
          "fe": {"FE9": [0.8, 0.84]}, "fe_plus_sg_delta": {"FE9+SG1": 0.17}}
    c = conv.charge_criterion(rb, rf)
    assert c["atom_max"] == "CB1" and c["max_abs_dq"] == pytest.approx(0.05)
    assert c["dq_fe"] == {"FE9": pytest.approx(-0.01)}
    assert c["ratio_fe"] == pytest.approx(0.01 / 0.16)
    assert c["ratio_fe_sg"] == pytest.approx(0.03 / 0.29)


def test_f640_fixed_density_cases_parse_types():
    fd = _load("f640_ddx_fixed_density")
    assert fd.parse_case("l9=") == ("l9", {})
    name, opts = fd.parse_case(
        "x=ddx_lmax:12,ddx_n_lebedev:2030,ddx_fmm:false,ddx_eta:0.1")
    assert name == "x"
    assert opts == {"ddx_lmax": 12, "ddx_n_lebedev": 2030,
                    "ddx_fmm": False, "ddx_eta": 0.1}
    assert isinstance(opts["ddx_lmax"], int)
