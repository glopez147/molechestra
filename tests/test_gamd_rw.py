"""GaMD reweighting by 2nd-order cumulants (analysis/gamd_rw.py)."""
from __future__ import annotations

import math
import random

import pytest

from molechestra.analysis import gamd_rw as g

T = 300.0
BETA = 1.0 / (g.KB * T)


def _two_states(n=20000, mA=4.0, mB=1.0, s=1.0, seed=7):
    """Trajectory biased 50/50 between A (x~1) and B (x~3), with a Gaussian dV of
    mean mA/mB and standard deviation s. For a Gaussian dV the 2nd cumulant is
    EXACT: p_j ~ p*_j exp(beta m_j + beta^2 s^2 / 2)."""
    rnd = random.Random(seed)
    x, dv = [], []
    for k in range(n):
        in_a = k % 2 == 0
        x.append(rnd.gauss(1.0 if in_a else 3.0, 0.15))
        dv.append(rnd.gauss(mA if in_a else mB, s))
    wA = math.exp(BETA * mA + 0.5 * BETA ** 2 * s ** 2)
    wB = math.exp(BETA * mB + 0.5 * BETA ** 2 * s ** 2)
    return x, dv, 100.0 * wA / (wA + wB)


def test_reweighted_fraction_matches_the_analytical_one():
    x, dv, expected = _two_states()
    inside = [v < 2.0 for v in x]
    raw = 100.0 * sum(inside) / len(inside)
    rw = g.fraction(inside, [x], dv, T, [0.1], [2.0])
    assert raw == pytest.approx(50.0, abs=0.5)        # biased: 50/50
    assert expected > 99                                 # A really dominates
    # the MINORITY population (0.65 %) is what tests the method: the error is
    # sampling error (estimating an exponential with ~10^4 frames), 2-6 %
    # relative. With the old fallback (global mean weight in sparsely
    # populated bins) it reached 17 %.
    assert (100 - rw) == pytest.approx(100 - expected, rel=0.10)


def test_without_boost_nothing_changes():
    rnd = random.Random(1)
    x = [rnd.uniform(0, 10) for _ in range(5000)]
    dv = [0.0] * 5000
    inside = [v < 4.0 for v in x]
    raw = 100.0 * sum(inside) / len(inside)
    assert g.fraction(inside, [x], dv, T, [0.1], [4.0]) == \
        pytest.approx(raw, abs=1e-6)


def test_pmf_marks_the_right_minimum_and_the_difference():
    x, dv, expected = _two_states()
    r = g.pmf([x], dv, T, [0.25])
    assert min(r["pmf"].values()) == 0.0
    center = {k: 0.5 * (r["bordes"][0][k[0]] + r["bordes"][0][k[0] + 1])
              for k in r["pmf"]}
    minimum = min(r["pmf"], key=r["pmf"].get)
    assert abs(center[minimum] - 1.0) < 0.3               # the minimum in A
    # wells: F_B - F_A ~ -kT ln(pB/pA) (with the same well shape)
    fa = min(v for k, v in r["pmf"].items() if center[k] < 2)
    fb = min(v for k, v in r["pmf"].items() if center[k] > 2)
    pa = expected / 100
    assert fb - fa == pytest.approx(-g.KB * T * math.log((1 - pa) / pa),
                                    abs=0.15)


def test_diagnostics_detect_non_gaussian_and_too_wide_dv():
    rnd = random.Random(2)
    gauss = [rnd.gauss(5.0, 1.0) for _ in range(20000)]
    d = g.diagnostics(gauss, T)
    assert d["reliable"] and abs(d["skewness"]) < 0.1
    assert d["anharmonicity"] < 0.02
    exp = [rnd.expovariate(0.1) for _ in range(20000)]   # skewed, wide
    d2 = g.diagnostics(exp, T)
    assert not d2["reliable"] and d2["skewness"] > 1.5
    assert d2["anharmonicity"] > d["anharmonicity"]


def test_read_log_and_match_frames(tmp_path):
    f = tmp_path / "gamd.log"
    lines = ["# Gaussian Accelerated Molecular Dynamics log file",
              "# All energy terms stored in units of kcal/mol",
              ("# ntwx,total_nstep,Unboosted-Potential-Energy,"
              "Unboosted-Dihedral-Energy,Total-Force-Weight,"
              "Dihedral-Force-Weight,Boost-Energy-Potential,"
              "Boost-Energy-Dihedral")]
    for k in range(1, 11):
        lines.append(f"  1000  {k * 1000}  -1000.0  500.0  0.9  0.8  "
                      f"{k * 0.5:.4f}  {k * 0.1:.4f}")
    f.write_text("\n".join(lines) + "\n")
    steps, dv = g.read_log(f)
    assert steps[:2] == [1000, 2000] and dv[1] == pytest.approx(1.2)
    # analyze with --start-frame 4 and --stride 2: rows = frames 4, 6, 8, 10, 12
    rows, missing = g.dv_per_row(steps, dv, 5, 4, 2, 1000)
    assert rows[:4] == pytest.approx([2.4, 3.6, 4.8, 6.0])
    assert rows[4] is None and missing == 1               # frame 12 does not exist
