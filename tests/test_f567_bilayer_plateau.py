"""F567: nothing checked that the area of a bilayer had stopped moving.

F546 (two real e2e, 1AFO in POPC:CHL1//POPC:POPE:POPS): the xy area kept
falling through the whole 2 ns production (-459 and -138 A^2/ns) and
`analyze` reported RMSD/RMSF/PCA without a word about the box.

Criterion of the literature: LiveCoMS best practices (Smith, Klauda & Sodt
2019, doi 10.33011/livecoms.1.1.5966, sec. 3.3.2): "track surface area per
lipid as a function of time and verify that this has reached equilibrium via
block averages and autocorrelation analysis", citing Venable, Brown & Pastor
2015 (doi 10.1016/j.chemphyslip.2015.07.014). No numerical threshold of drift
is published. molechestra's rule is its OWN statistical decision (declared as such
in the code and in ANALISIS): the window is split into two halves, the mean of
each half gets its block-averaging error (convergence.block_analysis, the one
that already corrects for autocorrelation), and the difference of the two
means is compared with its own uncertainty: |d| > 2 sigma_d is DRIFT, |d| <=
2 sigma_d with both block curves at their plateau is PLATEAU, anything else
is UNDETERMINED. The rates of the rule are measured below on synthetic series.
"""
from __future__ import annotations

import json
import logging
import math
import random
import struct
from pathlib import Path

import pytest

from molechestra.analysis import bilayer


# --------------------------------------------------------------------------- #
# a minimal Amber NetCDF trajectory (NetCDF classic, CDF-1)                     #
# --------------------------------------------------------------------------- #
def _name(s: str) -> bytes:
    b = s.encode()
    return struct.pack(">i", len(b)) + b + b"\0" * (-len(b) % 4)


def write_nc(path: Path, times, boxes, natom: int = 2) -> Path:
    """time (float), coordinates (float), cell_lengths and cell_angles
    (double), all record variables, as pmemd writes them."""
    dims = [("frame", 0), ("spatial", 3), ("atom", natom),
            ("cell_spatial", 3), ("cell_angular", 3)]
    did = {n: i for i, (n, _) in enumerate(dims)}
    rvars = [("time", ["frame"], 5, 4),
             ("coordinates", ["frame", "atom", "spatial"], 5, 4 * 3 * natom),
             ("cell_lengths", ["frame", "cell_spatial"], 6, 24),
             ("cell_angles", ["frame", "cell_angular"], 6, 24)]
    head = b"CDF\x01" + struct.pack(">i", len(times))
    head += struct.pack(">ii", 0x0A, len(dims))
    for n, size in dims:
        head += _name(n) + struct.pack(">i", size)
    head += struct.pack(">ii", 0, 0)                     # no global atts
    # the var list; `begin` is filled in after its length is known
    def var_list(begin0):
        out = struct.pack(">ii", 0x0B, len(rvars))
        off = begin0
        for n, ds, t, vsize in rvars:
            out += _name(n) + struct.pack(">i", len(ds))
            out += b"".join(struct.pack(">i", did[d]) for d in ds)
            out += struct.pack(">ii", 0, 0)              # no var atts
            out += struct.pack(">iii", t, vsize, off)
            off += vsize
        return out
    first = len(head) + len(var_list(0))
    body = b""
    for t, box in zip(times, boxes):
        body += struct.pack(">f", t)
        body += struct.pack(f">{3 * natom}f", *([0.0] * 3 * natom))
        body += struct.pack(">3d", *box)
        body += struct.pack(">3d", 90.0, 90.0, 90.0)
    path.write_bytes(head + var_list(first) + body)
    return path


def test_f567_reads_time_and_box_of_every_frame(tmp_path):
    times = [10.0, 30.0, 50.0]
    boxes = [(100.0, 101.0, 80.0), (99.0, 99.5, 81.0), (98.0, 98.0, 82.0)]
    t, b = bilayer.read_box_series(write_nc(tmp_path / "x.nc", times, boxes))
    assert t == pytest.approx(times)
    assert [tuple(x) for x in b] == [pytest.approx(x) for x in boxes]


def test_f567_a_trajectory_cut_short_gives_the_whole_frames(tmp_path):
    p = write_nc(tmp_path / "x.nc", [1.0, 2.0, 3.0],
                 [(10.0, 10.0, 10.0)] * 3)
    p.write_bytes(p.read_bytes()[:-30])                  # last frame cut
    t, _ = bilayer.read_box_series(p)
    assert t == pytest.approx([1.0, 2.0])


def test_f567_stretches_of_a_stage_are_joined_in_order(tmp_path):
    """F536: a stage halted by a box change is eqN.t01.nc, eqN.t02.nc, ...;
    a stretch restarts from the last restart of the one before, so the
    frames of the earlier stretch after that restart are dropped."""
    rep = tmp_path / "rep1"
    rep.mkdir()
    box = (90.0, 90.0, 80.0)
    write_nc(rep / "eq6.t01.nc", [20.0, 40.0, 60.0, 80.0], [box] * 4)
    write_nc(rep / "eq6.t02.nc", [80.0, 100.0, 120.0], [box] * 3)
    files = bilayer.stage_files(rep, "eq6")
    assert [f.name for f in files] == ["eq6.t01.nc", "eq6.t02.nc"]
    t, _ = bilayer.series(files)
    assert t == pytest.approx([20.0, 40.0, 60.0, 80.0, 100.0, 120.0])
    write_nc(rep / "eq5.nc", [1.0], [box])
    assert [f.name for f in bilayer.stage_files(rep, "eq5")] == ["eq5.nc"]


# --------------------------------------------------------------------------- #
# the rule                                                                     #
# --------------------------------------------------------------------------- #
def _ar1(n, phi, sd, rng, mean=10000.0, slope=0.0, dt=1.0):
    """AR(1) noise of stationary sd `sd` around mean + slope*t."""
    x, out = 0.0, []
    s = sd * math.sqrt(1 - phi * phi)
    for i in range(n):
        x = phi * x + rng.gauss(0.0, s)
        out.append(mean + slope * i * dt + x)
    return out


def test_f567_a_stationary_series_is_a_plateau():
    rng = random.Random(1)
    v = _ar1(250, 0.5, 40.0, rng)
    r = bilayer.plateau([20.0 * i for i in range(250)], v)
    assert r["verdict"] == "plateau", r


def test_f567_the_measured_drift_is_caught():
    """F546, sys_lo12n200: -138 A^2/ns on ~8000 A^2 of xy area (-1.7 %/ns).
    250 frames over 5 ns, the noise of the measured blocks (sd ~0.2 A^2 per
    molecule x ~120 molecules)."""
    rng = random.Random(2)
    dt_ns = 0.02
    v = _ar1(250, 0.5, 30.0, rng, mean=8000.0, slope=-138.0 * dt_ns)
    r = bilayer.plateau([1000.0 * dt_ns * i for i in range(250)], v)
    assert r["verdict"] == "drift", r
    assert r["slope_A2_per_ns"] == pytest.approx(-138.0, rel=0.25)


def test_f567_too_few_frames_cannot_say():
    r = bilayer.plateau([float(i) for i in range(12)], [1.0 * i for i in
                                                        range(12)])
    assert r["verdict"] == "undetermined"
    assert r["reason"]


def test_f567_rates_of_the_rule():
    """The rule is ours, so its rates are measured, not assumed (AR(1) noise
    of sd 40 A^2 on 8000 A^2, frames of 20 ps; the full table is in ANALISIS
    F567). It errs on the side of the WARNING: a stationary series is called
    drift more often than the nominal 5 % when the correlation time is long
    (the autocorrelation time of a short series is underestimated), while a
    drift like the one F546 measured is never called a plateau."""
    rng = random.Random(20261207)
    n_trials = 200

    def rate(n, phi, slope, verdict):
        times = [20.0 * i for i in range(n)]
        return sum(bilayer.plateau(times, _ar1(
            n, phi, 40.0, rng, mean=8000.0, slope=slope * 0.02))["verdict"]
            == verdict for _ in range(n_trials)) / n_trials

    assert rate(250, 0.8, 0.0, "drift") <= 0.12
    assert rate(250, 0.8, -138.0, "drift") == 1.0
    assert rate(125, 0.9, -138.0, "drift") == 1.0
    # the dangerous error: a real drift of -0.5 %/ns called a plateau
    assert rate(125, 0.9, -40.0, "plateau") <= 0.10


def test_f567_rule_is_declared_as_our_own():
    assert "molechestra's own" in bilayer.RULE
    assert "10.33011/livecoms.1.1.5966" in bilayer.CRITERION_SOURCE
    assert bilayer.PLATEAU_Z == 2.0


# --------------------------------------------------------------------------- #
# lipids per leaflet                                                           #
# --------------------------------------------------------------------------- #
def test_f567_head_atoms_are_p31_and_the_sterol_o1():
    names = ["P31", "N31", "C1", "O1", "C3", "P31", "O1"]
    resn = ["PC", "PC", "PA", "CHL", "CHL", "PE", "WAT"]
    assert bilayer.head_atoms(names, resn,
                              lipids={"PC", "PA", "PE", "CHL", "OL"}) == [
        0, 3, 5]


def test_f567_phosphate_heads_of_unknown_residues_are_reported():
    # revisor-cientifico: lipid_residues() reads lipid21.lib only; a head of
    # lipid_ext (or PH-, which its regex does not list) is not counted, and
    # the area per molecule of that leaflet comes out too large: say so
    names = ["P31", "P31", "P31", "O1"]
    resn = ["PC", "PIP", "PH-", "CHL"]
    assert bilayer.uncounted_heads(names, resn, lipids={"PC", "CHL"}) == [
        "PH-", "PIP"]
    assert bilayer.uncounted_heads(names[:1], resn[:1], lipids={"PC"}) == []


def test_f567_leaflets_by_the_sign_of_z_and_across_the_box_edge():
    # the bilayer straddles the z face of a box of c = 80: its centre (the
    # circular mean of the lipid atoms) is near z = 0 = 80
    c = 80.0
    z_lower = [65.0, 66.0, 64.5]           # centre at 80/0, lower = -15
    z_upper = [15.0, 14.0]                 # upper = +15
    lipid_z = [70.0, 75.0, 79.0, 1.0, 5.0, 10.0] + z_lower + z_upper
    up, low = bilayer.leaflet_counts(z_lower + z_upper, lipid_z, c)
    assert (up, low) == (2, 3)


# --------------------------------------------------------------------------- #
# analyze                                                                      #
# --------------------------------------------------------------------------- #
def _membrane_work(tmp_path, eq_values, prod_values=None):
    w = tmp_path
    rep = w / "rep1"
    rep.mkdir(parents=True)
    (w / "state.json").write_text(json.dumps({"version": 1, "stages": {
        "md-inputs": {"extra": {"membrane": True, "ntp": 3,
                                "eq_stages": [5.0, 0.0],
                                "membrane_eq_ps": 5000.0,
                                "membrane_eq_stage": "eq3",
                                "replicas": 1}}}}))
    n = len(eq_values)
    write_nc(rep / "eq3.nc", [1000.0 + 20.0 * i for i in range(n)],
             [(math.sqrt(a), math.sqrt(a), 80.0) for a in eq_values])
    if prod_values:
        m = len(prod_values)
        write_nc(rep / "md.nc", [6000.0 + 2.0 * i for i in range(m)],
                 [(math.sqrt(a), math.sqrt(a), 80.0) for a in prod_values])
    return w


def test_f567_analyze_warns_when_the_area_still_falls(tmp_path, caplog):
    rng = random.Random(3)
    eq = _ar1(250, 0.5, 30.0, rng, mean=8000.0, slope=-138.0 * 0.02)
    w = _membrane_work(tmp_path, eq)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        res = bilayer.check_work(w, prmtop=None,
                                 trajs=[[w / "rep1" / "md.nc"]])
    rep = res["replicas"]["rep1"]
    assert rep["equilibration"]["verdict"] == "drift"
    assert res["verdict"] == "drift"
    assert "WARNING" in caplog.text and "plateau" in caplog.text
    lines = "\n".join(bilayer.report_lines(res))
    assert "no plateau" in lines.lower()
    assert "molechestra's own" in lines
    # revisor-cientifico: how many windows, the measured false-alarm rate, no
    # claim that the bilayer "is not equilibrated", and the leaflets share xy
    assert res["windows_drift"] == 1 and res["windows"] == 1
    assert "1 of 1 window" in lines
    assert "false alarm" in lines and "6-18 %" in lines
    assert "not equilibrated" not in lines
    assert "share the xy" in lines


def test_f567_analyze_says_plateau_when_it_is_flat(tmp_path, caplog):
    rng = random.Random(4)
    eq = _ar1(250, 0.5, 30.0, rng, mean=8000.0)
    prod = _ar1(500, 0.5, 30.0, rng, mean=8000.0)
    w = _membrane_work(tmp_path, eq, prod)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        res = bilayer.check_work(w, prmtop=None,
                                 trajs=[[w / "rep1" / "md.nc"]])
    rep = res["replicas"]["rep1"]
    assert rep["equilibration"]["verdict"] == "plateau"
    assert rep["production"]["verdict"] == "plateau"
    assert res["verdict"] == "plateau"
    assert "plateau" not in caplog.text


def test_f567_a_water_system_is_not_checked(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"version": 1, "stages": {
        "md-inputs": {"extra": {"membrane": False}}}}))
    assert bilayer.check_work(tmp_path, prmtop=None, trajs=[]) is None


def test_f567_series_are_written_for_plotting(tmp_path):
    rng = random.Random(5)
    w = _membrane_work(tmp_path, _ar1(50, 0.5, 30.0, rng, mean=8000.0))
    out = tmp_path / "data"
    res = bilayer.check_work(w, prmtop=None, trajs=[[]], data_dir=out)
    dat = out / "bilayer_area_rep1_eq3.dat"
    assert dat.is_file()
    rows = [ln.split() for ln in dat.read_text().splitlines()
            if not ln.startswith("#")]
    assert len(rows) == 50
    assert float(rows[0][0]) == pytest.approx(0.0)       # ns from the start
    eq = res["replicas"]["rep1"]["equilibration"]
    assert eq["frames_in_stage"] == 50 and eq["n"] == 25   # second half
