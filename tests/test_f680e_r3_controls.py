"""F680 (e), cheap controls of R3 (ANALISIS, F680 (e) cosecha): the psi of
Psi4 on the small anion at lmax 8/12/14, compared with the C-PCM of the same
radii. The SCF runs on the shared workstation; what is fixed here is the bookkeeping that
decides which case is compared with which: a wrong tag would compare lmax 12
with the wrong radii, or overwrite the adopted lmax 10 cases.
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


def test_f680e_lmax_10_tags_do_not_change():
    # the cases of the F680 (e) run (~/f680e/out_r3) keep their names, so a
    # rerun with --reuse finds them instead of repeating them
    sa = _load("f680_small_anion")
    assert sa.case_tag("eq18", 1.1) == "eq18_r110"
    assert sa.case_tag("psi", 2.0, 10) == "psi_r200"
    assert sa.case_tag("gas", None, 14) == "gas"
    assert sa.case_tag("psi", 1.3, 14) == "psi_l14_r130"


def test_f680e_tags_round_trip_and_skip_the_arbiters():
    sa = _load("f680_small_anion")
    for model in ("eq18", "psi"):
        for s in (1.1, 1.2, 1.3, 1.5, 2.0):
            for lmax in (8, 10, 12, 14):
                tag = sa.case_tag(model, s, lmax)
                assert sa.parse_tag(tag) == (model, lmax,
                                             f"r{round(s * 100):03d}")
    for tag in ("gas", "cpcm_r110", "cpcm_uff"):
        assert sa.parse_tag(tag) is None


def test_f680e_only_lmax_moves_in_the_ddx_options():
    sa = _load("f680_small_anion")
    pcm = _load("f341_pcm_esp")
    base = sa.ddx_options(pcm, 1.1, 4.0)
    assert base["ddx_lmax"] == 10 and base["ddx_n_lebedev"] == 590
    for lmax in (8, 12, 14):
        o = sa.ddx_options(pcm, 1.1, 4.0, lmax)
        assert {k: o[k] for k in o if o[k] != base[k]} == {"ddx_lmax": lmax}
        # cavity grid of degree 41 stays above 2 lmax (f341_pcm_esp criterion)
        assert 41 > 2 * lmax


def test_f680e_plan_has_one_case_per_model_scaling_and_lmax():
    sa = _load("f680_small_anion")
    plan = sa.plan_cases("1.1,1.3", "1.1,1.3", "8,10,14", "eq18,psi")
    assert plan[0] == ("gas", None, 10)
    ddx = [c for c in plan if c[0] in ("eq18", "psi")]
    assert len(ddx) == len(set(ddx)) == 2 * 3 * 2
    assert [c for c in plan if c[0] == "cpcm"] == [("cpcm", 1.1, 10),
                                                    ("cpcm", 1.3, 10)]
    # the default plan is the one of F680 (e)
    old = sa.plan_cases("1.1,1.2", "1.1")
    assert old == [("gas", None, 10), ("eq18", 1.1, 10), ("psi", 1.1, 10),
                   ("eq18", 1.2, 10), ("psi", 1.2, 10), ("cpcm", 1.1, 10),
                   ("cpcm_uff", None, 10)]


def test_f680e_other_lmax_is_compared_with_the_cpcm_of_its_radii(tmp_path):
    sa = _load("f680_small_anion")
    for tag in ("gas", "cpcm_r110", "cpcm_r130", "psi_l14_r110",
                "psi_r110"):
        (tmp_path / tag).mkdir()
        np.save(tmp_path / tag / "esp.npy", np.zeros(3))
    ok = {"pass_positive_definite": True, "pass_gauss": True}
    results = {
        "gas": {"energy": -1.0, "mk_charges": [0.0, -1.0]},
        "cpcm_r110": {"energy": -1.10, "mk_charges": [0.1, -1.1],
                      "cavity_check": ok},
        "cpcm_r130": {"energy": -1.05, "mk_charges": [0.0, -1.0],
                      "cavity_check": ok},
        "psi_l14_r110": {"energy": -1.09, "mk_charges": [0.12, -1.12]},
        "psi_r110": {"energy": -1.095, "mk_charges": [0.1, -1.1]},
    }
    out = sa.compare(tmp_path, results)
    c = out["psi_l14_vs_cpcm_r110"]
    assert c["d_de_vs_gas_hartree"] == pytest.approx(0.01)
    assert c["max_dq_e"] == pytest.approx(0.02)
    assert c["cpcm_usable"] is True
    assert "psi_l14_vs_cpcm_r130" not in out
    assert "psi_vs_cpcm_r110" in out          # the lmax 10 comparison stays
