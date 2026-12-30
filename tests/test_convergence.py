"""Tests for molechestra/convergence.py (C#15: convergence and uncertainty).

What is protected, which is precisely what is easy to get wrong:
  * that block averaging DETECTS correlation (g >> 1 on a correlated series
    and g ~ 1 on white noise). A g that is always 1 would go unnoticed and
    return falsely small error bars;
  * that the bootstrap is REPRODUCIBLE (fixed seed): a CI that changes
    between runs cannot be published;
  * that with 3 replicas Student's t (4.303) is used and not the normal;
  * that the cosine content is ~1 for a pure cosine and ~0 for noise, which is
    the whole point of the indicator.

It is pure Python: neither cpptraj nor numpy is needed.
"""

from __future__ import annotations

import math
import pathlib
import random

import pytest

from molechestra.convergence import (
    MIN_BLOCKS,
    block_analysis,
    block_averages,
    bootstrap_ci,
    cosine_content,
    mean_sd,
    summary_across_replicas,
    t_critical,
)


def _white_noise(n: int, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def _ar1(n: int, phi: float = 0.95, seed: int = 2) -> list[float]:
    """Autoregressive series: the simplest model of a correlated MD.

    The correlation time is -1/ln(phi); with phi=0.95 that is ~19.5 steps, i.e.
    a theoretical statistical inefficiency g = (1+phi)/(1-phi) = 39."""
    rng = random.Random(seed)
    x = 0.0
    out = []
    for _ in range(n):
        x = phi * x + rng.gauss(0.0, 1.0)
        out.append(x)
    return out


# --------------------------------------------------------------------------- #
# mean_sd                                                                      #
# --------------------------------------------------------------------------- #
def test_sample_and_population_sd_differ_with_little_data():
    # 3 replicas: ddof=1 gives 22 % more sd than ddof=0, and that goes straight
    # into the error bar
    xs = [1.0, 2.0, 3.0]
    assert mean_sd(xs, ddof=1) == (2.0, pytest.approx(1.0))
    assert mean_sd(xs, ddof=0) == (2.0, pytest.approx(math.sqrt(2 / 3)))


def test_mean_sd_of_a_single_value_does_not_blow_up():
    assert mean_sd([5.0]) == (5.0, 0.0)
    assert mean_sd([]) != ()          # returns nan, nan without raising


# --------------------------------------------------------------------------- #
# block averaging                                                              #
# --------------------------------------------------------------------------- #
def test_blocks_discard_the_incomplete_tail():
    # 7 points in blocks of 3 -> 2 blocks, the seventh is dropped
    assert block_averages([1, 2, 3, 4, 5, 6, 7], 3) == [2.0, 5.0]
    assert block_averages([1, 2, 3], 1) == [1.0, 2.0, 3.0]


def test_zero_size_block_is_an_error():
    with pytest.raises(ValueError):
        block_averages([1, 2, 3], 0)


def test_white_noise_has_inefficiency_close_to_one():
    r = block_analysis(_white_noise(4000))
    assert r["n"] == 4000
    # with independent data the block error ~ the naive error
    assert 1.0 <= r["g"] < 2.5, r["g"]
    assert r["n_effective"] > 1500


def test_correlated_series_gives_large_inefficiency():
    """The essential bit: if this returned g~1 the error bars would be a lie."""
    r = block_analysis(_ar1(8000, phi=0.95))
    # theoretical g = (1+phi)/(1-phi) = 39; the estimator is noisy but it must
    # stay very clearly above 1
    assert r["g"] > 10, r["g"]
    assert r["sem"] > 3 * r["naive_sem"]
    assert r["n_effective"] < 8000 / 10


def test_more_correlation_means_fewer_independent_samples():
    low = block_analysis(_ar1(8000, phi=0.5, seed=7))
    high = block_analysis(_ar1(8000, phi=0.98, seed=7))
    assert high["g"] > low["g"]
    assert high["n_effective"] < low["n_effective"]


def test_constant_series_does_not_invent_error():
    r = block_analysis([2.5] * 500)
    assert r["sd"] == 0.0 and r["sem"] == 0.0
    assert r["g"] == 1.0 and r["n_effective"] == 500.0


def test_short_series_warns_that_the_error_is_uncorrected():
    r = block_analysis(list(range(MIN_BLOCKS - 1)))
    assert r["curve"] == []
    assert "uncorrected" in r["warning"].lower()
    # and it does not lie: it returns the naive error, not zero
    assert r["sem"] == r["naive_sem"] > 0


def test_too_little_data_returns_nothing():
    assert block_analysis([]) == {}
    assert block_analysis([1.0]) == {}


def test_warns_when_fewer_than_ten_independent_samples_remain():
    r = block_analysis(_ar1(300, phi=0.99, seed=3))
    if r["n_effective"] < 10:
        assert "n_effective" in r["warning"]


# --------------------------------------------------------------------------- #
# bootstrap                                                                    #
# --------------------------------------------------------------------------- #
def test_bootstrap_is_reproducible():
    vals = [1.0, 2.0, 5.0]
    assert bootstrap_ci(vals) == bootstrap_ci(vals)
    # and it changes if the seed is changed on purpose
    assert bootstrap_ci(vals, seed=1) != bootstrap_ci(vals, seed=2)


def test_bootstrap_interval_contains_the_mean_and_stays_in_range():
    vals = [1.0, 2.0, 5.0]
    r = bootstrap_ci(vals, n_boot=2000)
    mean = sum(vals) / 3
    assert r["ci_lo"] <= mean <= r["ci_hi"]
    # known property of the percentile with small n: it cannot leave the range
    assert min(vals) <= r["ci_lo"] and r["ci_hi"] <= max(vals)


def test_identical_replicas_give_a_null_interval():
    r = bootstrap_ci([3.0, 3.0, 3.0])
    assert r["ci_lo"] == r["ci_hi"] == 3.0
    assert r["sem_bootstrap"] == 0.0


def test_single_value_has_no_interval():
    assert bootstrap_ci([1.0]) == {}


# --------------------------------------------------------------------------- #
# summary across replicas                                                      #
# --------------------------------------------------------------------------- #
def test_three_replicas_use_student_t_not_the_normal():
    assert t_critical(2) == 4.303
    assert t_critical(100) == 1.960
    r = summary_across_replicas({"rep1": 10.0, "rep2": 12.0, "rep3": 14.0})
    assert r["n_replicas"] == 3
    assert r["mean"] == 12.0
    assert r["sd"] == pytest.approx(2.0)
    sem = 2.0 / math.sqrt(3)
    assert r["ci95_t"][0] == pytest.approx(12.0 - 4.303 * sem, abs=1e-3)
    assert r["ci95_t"][1] == pytest.approx(12.0 + 4.303 * sem, abs=1e-3)
    # the t CI is WIDER than the bootstrap with few replicas: that is why both
    # are given, plus the warning
    assert r["ci95_t"][0] < r["ci_lo"] and r["ci_hi"] < r["ci95_t"][1]
    assert "3 replicas" in r["warning"]


def test_summary_reports_the_relative_spread():
    r = summary_across_replicas({"rep1": 0.14, "rep2": 0.46, "rep3": 3.70})
    assert r["range"] == [0.14, 3.7]
    assert r["spread"] == pytest.approx(3.56)
    # the real 3ZDN case: a CV of 150 % says it all
    assert r["cv_pct"] > 100


def test_single_replica_has_no_uncertainty_to_report():
    assert summary_across_replicas({"rep1": 1.0}) == {}


def test_none_values_are_ignored():
    r = summary_across_replicas({"rep1": 1.0, "rep2": 3.0, "rep3": None})
    assert r["n_replicas"] == 2 and r["mean"] == 2.0


# --------------------------------------------------------------------------- #
# cosine content                                                               #
# --------------------------------------------------------------------------- #
def test_pure_cosine_gives_cosine_content_one():
    n = 2000
    series = [math.cos(math.pi * i / n) for i in range(n)]
    assert cosine_content(series, 1) == pytest.approx(1.0, abs=0.01)


def test_second_mode_is_detected_with_its_own_index():
    n = 2000
    series = [math.cos(2 * math.pi * i / n) for i in range(n)]
    assert cosine_content(series, 2) == pytest.approx(1.0, abs=0.01)
    # and the half-period cosine barely shows up in mode 1
    assert cosine_content(series, 1) < 0.05


def test_white_noise_has_no_cosine_content():
    assert cosine_content(_white_noise(4000, seed=11), 1) < 0.05


def test_constant_offset_does_not_change_the_result():
    """The series is centred: a PC of one replica does not have zero mean."""
    n = 1000
    base = [math.cos(math.pi * i / n) for i in range(n)]
    shifted = [x + 37.0 for x in base]
    assert cosine_content(shifted, 1) == pytest.approx(
        cosine_content(base, 1), abs=1e-9)


def test_constant_or_empty_series():
    assert cosine_content([5.0] * 100, 1) == 0.0
    assert cosine_content([], 1) is None
    assert cosine_content([1.0], 1) is None
    assert cosine_content([1.0, 2.0], 0) is None


# --------------------------------------------------------------------------- #
# Integration: the cpptraj .dat files -> the summary convergence block        #
# --------------------------------------------------------------------------- #
def _write_dat(p, cols, rows):
    txt = "#Frame " + " ".join(cols) + "\n"
    for i, f in enumerate(rows, 1):
        txt += f"{i:8d} " + " ".join(f"{x:12.4f}" for x in f) + "\n"
    p.write_text(txt, encoding="utf-8")


def _fake_cfg(tmp_path, n=800):
    """Three replicas with synthetic .dat files, correlated on purpose."""
    from molechestra.s12_analyze import AnaCfg, TopoMap

    out = tmp_path / "analysis"
    (out / "data").mkdir(parents=True)
    data = out / "data"
    proj = []
    for rep in (1, 2, 3):
        rng = random.Random(rep)
        x = 0.0
        bb, dist, ang = [], [], []
        for k in range(n):
            x = 0.97 * x + rng.gauss(0, 1)
            bb.append([1.5 + 0.1 * x])
            dist.append([3.6 + 0.4 * x])
            ang.append([148.0 + 12.0 * x])
        _write_dat(data / f"rep{rep}_rmsd_bb.dat", ["bb"], bb)
        _write_dat(data / f"rep{rep}_dist.dat", ["d_C7_N5"], dist)
        _write_dat(data / f"rep{rep}_angle.dat", ["a_nac"], ang)
        # PC1 = pure cosine (pure diffusion), PC2 = noise
        for k in range(n):
            proj.append([math.cos(math.pi * k / n),
                         random.Random(1000 + k).gauss(0, 1)])
    _write_dat(data / "pca_proyeccion.dat", ["Mode1", "Mode2"], proj)

    return AnaCfg(
        work=tmp_path, outdir=out, prmtop=tmp_path / "x.prmtop",
        trajs=[tmp_path / f"r{i}.nc" for i in (1, 2, 3)], ref=None,
        analyses=["rmsd", "dist", "pca"], stride=1, start=1, stop="last",
        topo=TopoMap(resnames=["ALA"], protein=[1], ligand=[2]),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=2, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False, nac_angle=(150.0, 180.0), n_boot=500)


def _fake_res(cfg):
    from molechestra.s12_analyze import _summarise_nac, _series, _stats

    res = {"replicas": {}}
    for i in (1, 2, 3):
        d = cfg.data / f"rep{i}"
        rep = {"rmsd_bb": {k: _stats(v) for k, v in
                           _series(pathlib.Path(f"{d}_rmsd_bb.dat")).items()},
               "dist": {}}
        for k, v in _series(pathlib.Path(f"{d}_dist.dat")).items():
            st = _stats(v)
            st["pct_below_cutoff"] = round(
                100 * sum(1 for x in v if x < 4.0) / len(v), 2)
            rep["dist"][k] = st
        rep["nac"] = _summarise_nac(cfg, pathlib.Path(f"{d}_dist.dat"),
                                  pathlib.Path(f"{d}_angle.dat"),
                                  pathlib.Path(f"{d}_face.dat"))
        res["replicas"][f"rep{i}"] = rep
    return res


def test_full_convergence_on_synthetic_dat(tmp_path):
    from molechestra.s12_analyze import _convergence, _convergence_table

    cfg = _fake_cfg(tmp_path)
    res = _fake_res(cfg)
    conv = _convergence(cfg, res, ["rmsd", "dist", "pca"])
    res["convergence"] = conv

    # between replicas: there is an error bar for the distance and for the %NAC
    between = conv["across_replicas"]
    assert any(k.startswith("d_C7_N5") and "mean" in k for k in between)
    assert any("% NAC" in k for k in between)
    for v in between.values():
        assert v["n_replicas"] == 3
        assert v["ci95_t"][0] <= v["mean"] <= v["ci95_t"][1]

    # within each replica: the series is AR(0.97), it must detect g >> 1
    within = conv["within_replica"]
    assert set(within) == {"rep1", "rep2", "rep3"}
    assert within["rep1"]["d_C7_N5"]["g"] > 5
    # the %NAC has its own error bar, taken from the 0/1 series
    assert within["rep1"]["d_C7_N5 (% NAC)"]["sem"] > 0

    # the curve goes to the .dat and NOT to the json (hundreds of points)
    assert "curve" not in within["rep1"]["d_C7_N5"]
    curve = (cfg.data / "block_averaging.dat").read_text().splitlines()
    assert curve[0].startswith("#replica")
    assert len(curve) > 10

    # cosine content: the synthetic PC1 is a pure cosine -> diffusion
    assert conv["cosine_content"]["rep1"]["PC1"] == pytest.approx(1.0, abs=0.01)
    assert conv["cosine_content"]["rep1"]["PC2"] < 0.2

    # and all of this shows up in the report
    md = "\n".join(_convergence_table(res))
    for txt in ("Convergence and uncertainty", "CI95 (t)", "effective n",
                "Cosine content", "block_averaging.dat"):
        assert txt in md


def test_without_pca_no_cosine_content(tmp_path):
    from molechestra.s12_analyze import _convergence

    cfg = _fake_cfg(tmp_path)
    conv = _convergence(cfg, _fake_res(cfg), ["rmsd", "dist"])
    assert "cosine_content" not in conv
    assert conv["within_replica"]


def test_replicas_of_different_length_do_not_break_cosine_content(tmp_path,
                                                                caplog):
    """If the projection cannot be split, it is skipped with a clear warning."""
    from molechestra.s12_analyze import _convergence

    cfg = _fake_cfg(tmp_path, n=800)
    # one replica is shortened: the projection (2400 frames) no longer fits
    d = cfg.data / "rep3_rmsd_bb.dat"
    lines = d.read_text().splitlines()
    d.write_text("\n".join(lines[:401]) + "\n", encoding="utf-8")
    (cfg.data / "rep3_dist.dat").unlink()

    with caplog.at_level("WARNING"):
        conv = _convergence(cfg, _fake_res(cfg), ["rmsd", "dist", "pca"])
    assert "cosine_content" not in conv
    assert any("cosine content" in r.getMessage() for r in caplog.records)


def test_single_replica_says_so_instead_of_inventing_an_interval(tmp_path):
    from molechestra.s12_analyze import _convergence

    cfg = _fake_cfg(tmp_path)
    cfg.trajs = cfg.trajs[:1]
    res = _fake_res(cfg)
    res["replicas"] = {"rep1": res["replicas"]["rep1"]}
    conv = _convergence(cfg, res, ["rmsd", "dist"])
    assert "across_replicas" not in conv
    assert "a single replica" in conv["replicas_warning"]


def test_rare_observable_warns_that_effective_n_counts_frames(tmp_path):
    """5000 frames with 7 hits are 7 data points, not 900. The sem reflects it
    correctly but n_efectivo does not, so it has to be said."""
    from molechestra.s12_analyze import _blocks_of_one_replica

    cfg = _fake_cfg(tmp_path)
    # force a very rare %NAC: the angle almost never reaches the threshold
    for i in (1, 2, 3):
        cols = ["a_nac"]
        rows = [[100.0] for _ in range(800)]
        rows[10] = rows[400] = rows[700] = [170.0]
        _write_dat(cfg.data / f"rep{i}_angle.dat", cols, rows)

    r = _blocks_of_one_replica(cfg, 1, ["rmsd", "dist"])["d_C7_N5 (% NAC)"]
    assert r["frames_nac"] <= 3
    assert "not events" in r["warning"]


def test_interval_including_zero_is_flagged(tmp_path, caplog):
    """The real 3ZDN case: %NAC = 1.4 +- 1.1 with CI95 [-3.5, 6.3]."""
    from molechestra.s12_analyze import _log_convergence

    res = {"convergence": {"across_replicas": {
        "d (% NAC)": {"mean": 1.433, "sd": 1.969, "sem": 1.137,
                      "ci95_t": [-3.46, 6.326], "range": [0.14, 3.7],
                      "n_replicas": 3, "cv_pct": 137.0,
                      "per_replica": {"rep1": 0.14}},
        "bb (mean, A)": {"mean": 1.076, "sd": 0.052, "sem": 0.030,
                          "ci95_t": [0.948, 1.204], "range": [1.02, 1.13],
                          "n_replicas": 3, "cv_pct": 4.8,
                          "per_replica": {"rep1": 1.08}},
    }}}
    with caplog.at_level("WARNING"):
        _log_convergence(res)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("INCLUDES ZERO" in m and "% NAC" in m for m in msgs)
    # the backbone RMSD is well measured: nothing is warned about it
    assert not any("bb (mean" in m for m in msgs)


# --------------------------------------------------------------------------- #
# Reproducibility checklist (Grossfield et al., LiveCoMS 1:5067, 2019):       #
# for each observable, the between-replica CI with its n and the independent  #
# samples of each replica, together and with the method stated                #
# --------------------------------------------------------------------------- #
def test_per_observable_joins_between_replica_ci_with_g_and_effective_n():
    from molechestra.convergence import per_observable

    between = {"bb (mean, A)": {"n_replicas": 3, "mean": 1.5, "sem": 0.1,
                               "ci95_t": [1.07, 1.93], "sd": 0.17},
             "d (% < threshold)": {"n_replicas": 3, "mean": 10.0, "sem": 1.0,
                                "ci95_t": [5.7, 14.3], "sd": 1.7}}
    within = {"rep1": {"bb": {"g": 40.0, "n_effective": 20.0, "n": 800}},
              "rep2": {"bb": {"g": 20.0, "n_effective": 40.0, "n": 800}},
              "rep3": {"bb": {"g": 10.0, "n_effective": 80.0, "n": 800}}}
    po = per_observable(between, within)
    bb = po["bb (mean, A)"]
    assert bb["n_replicas"] == 3 and bb["ci95_t"] == [1.07, 1.93]
    assert bb["g_per_replica"] == {"rep1": 40.0, "rep2": 20.0, "rep3": 10.0}
    assert bb["n_effective_per_replica"]["rep3"] == 80.0
    assert bb["n_effective_total"] == 140.0
    assert bb["frames_per_replica"] == {"rep1": 800, "rep2": 800,
                                        "rep3": 800}
    # an observable without its own time series does not invent a g
    d = po["d (% < threshold)"]
    assert d["g_per_replica"] == {} and d["n_effective_total"] is None
    # and there is no verdict: no field says "convergido"
    assert not any("convergid" in k or "veredicto" in k for k in bb)


def test_uncertainty_method_cites_its_sources():
    from molechestra.convergence import UNCERTAINTY_METHOD

    txt = json_dump = str(UNCERTAINTY_METHOD)
    assert "Flyvbjerg" in txt and "Grossfield" in txt
    assert "10.33011/livecoms.1.1.5067" in json_dump
    assert "n/g" in UNCERTAINTY_METHOD["n_effective"]


def test_summary_convergence_has_per_observable_and_method(tmp_path):
    from molechestra.s12_analyze import _convergence, _convergence_table

    cfg = _fake_cfg(tmp_path)
    res = _fake_res(cfg)
    conv = _convergence(cfg, res, ["rmsd", "dist"])
    res["convergence"] = conv
    po = conv["per_observable"]
    bb = po["bb (mean, A)"]
    assert bb["n_replicas"] == 3
    assert set(bb["g_per_replica"]) == {"rep1", "rep2", "rep3"}
    assert bb["n_effective_total"] == pytest.approx(
        sum(conv["within_replica"][r]["bb"]["n_effective"]
            for r in ("rep1", "rep2", "rep3")), abs=0.2)
    nac = next(k for k in po if "% NAC" in k)
    assert po[nac]["g_per_replica"]
    assert "Flyvbjerg" in str(conv["method"])
    md = "\n".join(_convergence_table(res))
    assert "Per observable" in md and "total effective n" in md


def test_summary_states_from_which_frame_it_was_analysed(tmp_path):
    """Grossfield 2019 asks to state what was discarded: the summary says from
    and up to which production frame was measured, and so does RESUMEN.md."""
    import json as _json

    from molechestra.analysis.report import _summarize

    cfg = _fake_cfg(tmp_path)
    cfg.start, cfg.stop = 101, "700"
    res = _summarize(cfg, ["rmsd", "dist"])
    assert res["start_frame"] == 101 and res["stop_frame"] == "700"
    s = _json.loads((cfg.outdir / "summary.json").read_text(encoding="utf-8"))
    assert s["start_frame"] == 101
    assert "per_observable" in s["convergence"]


# --------------------------------------------------------------------------- #
# F139: without a plateau, g is a lower bound and n/g an upper bound           #
# --------------------------------------------------------------------------- #
def test_correlation_longer_than_the_largest_block_is_not_plateau_f139():
    """AR(1) with phi = 0.99 (real g 199) on 2500 points: the largest block
    with >= 10 blocks is 128 frames, smaller than g. None of 30 series
    may come out "flattened". This is the regime of the slow 3ZDN series
    (pymbar gives g 379-664 on the backbone RMSD), not a copy of them.
    With the previous criterion (last point against the previous one, errors
    added linearly) about 2 in 3 series passed as plateau."""
    flattened = sum(block_analysis(_ar1(2500, phi=0.99, seed=100 + s))["plateau"]
                    is True for s in range(30))
    assert flattened == 0


def test_white_noise_almost_always_reaches_the_plateau_f139():
    """The cost of the criterion: false 'no plateau' on white noise. Measured
    over 200 seeds it gives ~5 %; here 60 seeds and up to 15 % is allowed."""
    no_plateau = sum(block_analysis(_ar1(2500, phi=0.0, seed=500 + s))["plateau"] is not True
              for s in range(60))
    assert no_plateau <= 9


def test_per_observable_says_which_replicas_did_not_reach_the_plateau_f139():
    from molechestra.convergence import per_observable

    between = {"bb (mean, A)": {"n_replicas": 2, "mean": 1.5, "sem": 0.1,
                               "ci95_t": [0.2, 2.8], "sd": 0.14}}
    within = {"rep1": {"bb": {"g": 98.6, "n_effective": 25.4, "n": 2500,
                              "plateau": False}},
              "rep2": {"bb": {"g": 20.0, "n_effective": 125.0, "n": 2500,
                              "plateau": True}}}
    bb = per_observable(between, within)["bb (mean, A)"]
    assert bb["no_plateau"] == ["rep1"]


def test_per_observable_table_writes_bounds_without_plateau_f139(tmp_path):
    from molechestra.s12_analyze import _convergence_table

    conv = {"per_observable": {"bb (mean, A)": {
        "n_replicas": 2, "mean": 1.5, "sd": 0.1, "sem": 0.07,
        "ci95_t": [0.6, 2.4], "frames_per_replica": {"rep1": 2500,
                                                     "rep2": 2500},
        "g_per_replica": {"rep1": 98.57, "rep2": 20.0},
        "n_effective_per_replica": {"rep1": 25.4, "rep2": 125.0},
        "n_effective_total": 150.4, "no_plateau": ["rep1"]}}}
    md = "\n".join(_convergence_table({"convergence": conv}))
    row = next(x for x in md.splitlines() if x.startswith("| bb (mean"))
    assert "≥98.57" in row and "≤25.4" in row
    assert "| 20.0" in row or ", 20.0" in row     # rep2 got there: no bound
    assert "≤150.4" in row                          # the total inherits the bound
    assert "bound" in md


def test_without_points_for_the_curve_g_is_a_bound_f139():
    """Fewer than 10 points: no curve, g = 1 uncorrected. It is a lower
    bound, not a 'no correlation'."""
    r = block_analysis([0.1, 0.5, 0.2, 0.9, 0.3])
    assert r["plateau"] is None and r["g"] == 1.0


def test_too_short_curve_does_not_evaluate_the_plateau_f139():
    """10 to 39 points: the curve has 1 or 2 block sizes and the criterion
    needs the last one and the one 2 doublings earlier: 'not evaluable', bound."""
    for n in (15, 30):
        r = block_analysis(_ar1(n, phi=0.0, seed=3))
        assert r["plateau"] is None, n
        assert "bound" in r["warning"]


def test_per_observable_counts_non_evaluable_as_bound_f139():
    from molechestra.convergence import per_observable

    between = {"bb (mean, A)": {"n_replicas": 1, "mean": 1.0}}
    within = {"rep1": {"bb": {"g": 1.0, "n_effective": 5.0, "n": 5,
                              "plateau": None}}}
    assert per_observable(between, within)["bb (mean, A)"]["no_plateau"] == [
        "rep1"]
