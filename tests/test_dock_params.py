"""Tests for the publishable docking parameters (molechestra/dockparams.py).

What is protected here:
  * that the molechestra DEFAULT is the publication preset and not the Vina defaults;
  * that the 'legacy' preset still reproduces what ran on 5G6R and 3ZDN;
  * that the command line always wins over the preset;
  * that energy_range stays EXPLICIT (its real default in the Vina API is 3.0 and
    it silently trims the requested poses);
  * that the convergence measurement across independent runs tells the truth.
"""

from __future__ import annotations

import argparse

import pytest

from molechestra import dockparams
from molechestra.errors import PreflightError


def _args(**kw):
    base = {"dock_preset": None, "exhaustiveness": None, "poses": None,
                "energy_range": None, "min_rmsd": None, "dock_runs": None, "spacing": None,
                "max_evals": None, "seed": None, "sf": None}
    base.update(kw)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------- #
# Presets                                                                      #
# --------------------------------------------------------------------------- #
def test_default_is_the_publication_preset():
    p = dockparams.resolve(_args())
    assert p.preset == "publication"
    assert p.exhaustiveness == 32
    assert p.n_poses == 20
    assert p.runs == 3


def test_energy_range_is_explicit_and_above_the_vina_default():
    """The Vina API defaults to energy_range=3.0 in energies() and
    write_poses(): asking for 20 poses returned fewer without warning."""
    p = dockparams.resolve(_args())
    assert p.energy_range == 4.0


def test_legacy_reproduces_5g6r_and_3zdn():
    p = dockparams.resolve(_args(dock_preset="legacy"))
    assert (p.exhaustiveness, p.n_poses, p.runs, p.energy_range) == \
           (32, 20, 1, 3.0)


def test_screen_is_the_vina_defaults():
    p = dockparams.resolve(_args(dock_preset="screen"))
    assert (p.exhaustiveness, p.n_poses, p.energy_range) == (8, 9, 3.0)


def test_exhaustive_raises_search_and_runs():
    p = dockparams.resolve(_args(dock_preset="exhaustive"))
    assert p.exhaustiveness == 64 and p.runs == 5


def test_every_preset_has_its_rationale():
    """The preset is reported in the methods: it must come with its explanation."""
    for name in dockparams.PRESETS:
        assert dockparams.PRESET_NOTES.get(name)


def test_command_line_wins_over_the_preset():
    p = dockparams.resolve(_args(dock_preset="screen", exhaustiveness=64,
                                 dock_runs=7, poses=30))
    assert (p.exhaustiveness, p.runs, p.n_poses) == (64, 7, 30)
    assert p.energy_range == 3.0        # what was not passed comes from the preset


def test_unknown_preset_aborts():
    with pytest.raises(PreflightError, match="dock-preset"):
        dockparams.resolve(_args(dock_preset="nada"))


def test_invalid_scoring_aborts():
    with pytest.raises(PreflightError, match="scoring"):
        dockparams.resolve(_args(sf="autodock5"))


def test_ad4_scoring_aborts_before_vina():
    """F102: with sf_name='ad4' Vina 1.2 does not accept a rigid receptor and kills
    the process from C++ in set_receptor. It must be stopped at validation,
    with a message saying why (it also arrives via --config/state.json)."""
    with pytest.raises(PreflightError, match="ad4.*rigid receptor"):
        dockparams.resolve(_args(sf="ad4"))


def test_cli_does_not_offer_ad4():
    from molechestra.cli import build_parser
    with pytest.raises(SystemExit):
        build_parser().parse_args(["dock", "--sf", "ad4"])


@pytest.mark.parametrize("kw", [
    {"exhaustiveness": 0}, {"poses": 0}, {"dock_runs": 0},
    {"energy_range": 0}, {"min_rmsd": -1}, {"spacing": 0},
])
def test_impossible_values_abort(kw):
    with pytest.raises(PreflightError):
        dockparams.resolve(_args(**kw))


def test_warns_when_a_single_run_is_requested(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        dockparams.resolve(_args(dock_runs=1))
    assert any("converge" in r.getMessage() for r in caplog.records)


def test_describe_carries_everything_reported():
    d = dockparams.describe(dockparams.resolve(_args()))
    for field in ("preset", "exhaustiveness", "poses", "energy_range",
                  "min_rmsd", "runs", "grid", "seed"):
        assert field in d


# --------------------------------------------------------------------------- #
# Seeds of the independent runs                                               #
# --------------------------------------------------------------------------- #
def test_seeds_are_distinct_and_deterministic():
    p = dockparams.resolve(_args(dock_runs=4, seed=42))
    s = dockparams.run_seeds(p)
    assert s[0] == 42            # a single run reproduces the usual result
    assert len(set(s)) == 4
    assert s == dockparams.run_seeds(
        dockparams.resolve(_args(dock_runs=4, seed=42)))


# --------------------------------------------------------------------------- #
# Convergence                                                                  #
# --------------------------------------------------------------------------- #
def _run(seed, aff, coords):
    return {"seed": seed, "best_affinity": aff, "top_coords": coords}


def test_convergence_detects_agreement():
    base = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    c = dockparams.convergence([_run(1, -8.5, base),
                                _run(2, -8.4, base),
                                _run(3, -8.5, base)])
    assert c["converged"] is True
    assert c["max_top_pose_rmsd"] == 0.0
    assert "CONVERGE" in c["verdict"]
    assert c["runs_same_pose"] == 3


def test_convergence_detects_different_poses():
    """If the runs land in different sites, that pose cannot be taken to
    50 ns of MD without looking at it."""
    a = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    b = [[9.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    c = dockparams.convergence([_run(1, -8.5, a), _run(2, -8.5, b)])
    assert c["converged"] is False
    assert "DOES NOT CONVERGE" in c["verdict"]
    assert c["max_top_pose_rmsd"] == 9.0


def test_convergence_detects_scattered_score():
    base = [[0.0, 0.0, 0.0]]
    c = dockparams.convergence([_run(1, -9.5, base),
                                _run(2, -7.0, base)])
    assert c["converged"] is False
    assert c["score_spread"] == 2.5


def test_convergence_uses_2_angstrom_threshold():
    """2.0 A is the standard 'correct pose' threshold in docking validation."""
    assert dockparams.POSE_SAME_RMSD == 2.0
    base = [[0.0, 0.0, 0.0]]
    near = [[1.9, 0.0, 0.0]]
    far = [[2.1, 0.0, 0.0]]
    assert dockparams.convergence(
        [_run(1, -8.0, base), _run(2, -8.0, near)])["converged"] is True
    assert dockparams.convergence(
        [_run(1, -8.0, base), _run(2, -8.0, far)])["converged"] is False


def test_single_run_does_not_fake_convergence():
    c = dockparams.convergence([_run(1, -8.0, [[0, 0, 0]])])
    assert c["converged"] is None
    assert "was not measured" in c["verdict"]


def test_best_affinity_is_the_one_reported():
    base = [[0.0, 0.0, 0.0]]
    c = dockparams.convergence([_run(1, -8.0, base),
                                _run(2, -8.3, base),
                                _run(3, -7.9, base)])
    assert c["best_affinity"] == -8.3


def test_pose_rmsd_does_not_compare_the_incomparable():
    assert dockparams.pose_rmsd([[0, 0, 0]], [[0, 0, 0], [1, 1, 1]]) is None
    assert dockparams.pose_rmsd([], []) is None
    assert dockparams.pose_rmsd(None, [[0, 0, 0]]) is None


# --------------------------------------------------------------------------- #
# Reading poses from the pdbqt                                                 #
# --------------------------------------------------------------------------- #
def test_heavy_coords_ignores_hydrogens_and_the_second_model():
    pdbqt = (
        "MODEL 1\n"
        "ATOM      1  C1  LIG A   1       1.000   2.000   3.000  0.00  0.00 "
        "   +0.000 C \n"
        "ATOM      2  H1  LIG A   1       9.000   9.000   9.000  0.00  0.00 "
        "   +0.000 HD\n"
        "ENDMDL\n"
        "MODEL 2\n"
        "ATOM      1  C1  LIG A   1       7.000   7.000   7.000  0.00  0.00 "
        "   +0.000 C \n"
        "ENDMDL\n")
    assert dockparams.heavy_coords_first_pose(pdbqt) == [[1.0, 2.0, 3.0]]


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def test_cli_exposes_every_parameter():
    from molechestra.cli import build_parser
    a = build_parser().parse_args([
        "dock", "-o", "w", "--dock-preset", "exhaustive", "--exhaustiveness",
        "48", "--poses", "25", "--energy-range", "6", "--min-rmsd", "2",
        "--dock-runs", "4", "--spacing", "0.3", "--max-evals", "1000",
        "--seed", "7", "--sf", "vinardo"])
    assert (a.dock_preset, a.exhaustiveness, a.poses, a.energy_range,
            a.min_rmsd, a.dock_runs, a.spacing, a.max_evals, a.seed,
            a.sf) == ("exhaustive", 48, 25, 6.0, 2.0, 4, 0.3, 1000, 7,
                      "vinardo")


def test_changing_docking_parameters_invalidates_the_stage():
    """F7: with --skip-existing, changing the sampling must re-run 'dock'."""
    from molechestra.state import STAGE_ARGS
    for flag in ("dock_preset", "exhaustiveness", "poses", "energy_range",
                 "min_rmsd", "dock_runs", "spacing", "seed", "sf"):
        assert flag in STAGE_ARGS["dock"], flag


# --------------------------------------------------------------------------- #
# The 'dock' stage with several independent runs                              #
# --------------------------------------------------------------------------- #
class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _ctx_dock(tmp_path, **extra):
    """Minimal work dir with what 'dock' needs as input."""
    import json

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    (work / "receptor.pdbqt").write_text("x")
    (work / "lig.pdbqt").write_text("x")
    (work / "center.json").write_text(json.dumps(
        {"center": [0, 0, 0], "box": [20, 20, 20], "source": "cofactor"}))
    base = {"box": None, "exhaustiveness": None, "poses": None, "seed": None, "sf": None,
                "energy_range": None, "min_rmsd": None, "dock_runs": None, "spacing": None,
                "max_evals": None, "dock_preset": None}
    base.update(extra)
    args = _Args(**base)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def _pdbqt(x):
    return ("MODEL 1\n"
            f"ATOM      1  C1  LIG A   1    {x:8.3f}   0.000   0.000  0.00  "
            "0.00    +0.000 C \n"
            "ENDMDL\n")


def test_dock_runs_independent_runs_and_measures_convergence(
        tmp_path, monkeypatch):
    """The default preset runs 3 times with different seeds and leaves the
    convergence verdict in dock_energies.json."""
    import json

    from molechestra import s05_dock

    seen = []

    def fake(receptor, ligand, center, box, dp, seed, out):
        seen.append(seed)
        out.write_text(_pdbqt(0.0))        # all give the same pose
        return [-8.5, -8.0]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path)
    s05_dock.dock(ctx)

    assert len(seen) == 3 and len(set(seen)) == 3
    e = json.loads((ctx.work / "dock_energies.json").read_text())
    assert e["params"]["preset"] == "publication"
    assert e["params"]["runs"] == 3
    assert e["convergence"]["converged"] is True
    assert e["convergence"]["n_runs"] == 3
    # each run's pdbqt is kept: it is the artefact of the analysis
    for i in (1, 2, 3):
        assert (ctx.work / f"dock_out_pocket1_run{i}.pdbqt").exists()
    assert (ctx.work / "dock_out.pdbqt").exists()


def test_dock_marks_not_converged_when_runs_disagree(
        tmp_path, monkeypatch):
    import json

    from molechestra import s05_dock

    calls = {"n": 0}

    def fake(receptor, ligand, center, box, dp, seed, out):
        calls["n"] += 1
        out.write_text(_pdbqt(0.0 if calls["n"] == 1 else 9.0))
        return [-8.5]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path)
    s05_dock.dock(ctx)
    e = json.loads((ctx.work / "dock_energies.json").read_text())
    assert e["convergence"]["converged"] is False
    assert ctx.state.data["meta"]["dock_converged"] is False


def test_dock_promotes_the_best_scoring_run(tmp_path, monkeypatch):
    from molechestra import s05_dock

    n = {"i": 0}

    def fake(receptor, ligand, center, box, dp, seed, out):
        n["i"] += 1
        out.write_text(_pdbqt(float(n["i"])))
        return [-7.0, -9.9, -8.0][n["i"] - 1:n["i"]] or [-7.0]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path)
    s05_dock.dock(ctx)
    # run 2 had -9.9: its pdbqt is the one kept as dock_out.pdbqt
    assert ctx.work.joinpath("dock_out.pdbqt").read_text() == _pdbqt(2.0)


def test_dock_with_legacy_creates_no_per_run_files(tmp_path, monkeypatch):
    """Compatibility: with a single run, the poses go straight to
    dock_out.pdbqt as always."""
    from molechestra import s05_dock

    def fake(receptor, ligand, center, box, dp, seed, out):
        out.write_text(_pdbqt(0.0))
        return [-8.0]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path, dock_preset="legacy")
    s05_dock.dock(ctx)
    assert (ctx.work / "dock_out.pdbqt").exists()
    assert not (ctx.work / "dock_out_pocket1_run1.pdbqt").exists()


def test_dock_energies_is_the_methods_record(tmp_path, monkeypatch):
    """It must carry everything that has to be reported in a paper."""
    import json

    from molechestra import s05_dock

    def fake(receptor, ligand, center, box, dp, seed, out):
        out.write_text(_pdbqt(0.0))
        return [-8.0]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path)
    s05_dock.dock(ctx)
    e = json.loads((ctx.work / "dock_energies.json").read_text())
    for field in ("engine", "params", "preset_note", "convergence", "center",
                  "box", "affinities", "seed_effective"):
        assert field in e, field
    assert "Vina" in e["engine"]
    for field in ("exhaustiveness", "n_poses", "energy_range", "min_rmsd",
                  "runs", "spacing", "sf", "preset"):
        assert field in e["params"], field


def test_dock_passes_the_effective_parameters_to_vina(tmp_path, monkeypatch):
    """What is configured must actually reach the call."""
    from molechestra import s05_dock

    received = {}

    def fake(receptor, ligand, center, box, dp, seed, out):
        received.update(dp.as_dict())
        out.write_text(_pdbqt(0.0))
        return [-8.0]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path, exhaustiveness=48, poses=25, energy_range=6.0,
                    min_rmsd=2.0, spacing=0.3, sf="vinardo", dock_runs=1)
    s05_dock.dock(ctx)
    assert received["exhaustiveness"] == 48
    assert received["n_poses"] == 25
    assert received["energy_range"] == 6.0
    assert received["min_rmsd"] == 2.0
    assert received["spacing"] == 0.3
    assert received["sf"] == "vinardo"


# --------------------------------------------------------------------------- #
# F194 (part 2): a run that fails must BE RECORDED                            #
# --------------------------------------------------------------------------- #
def test_f194_a_failed_run_is_not_reported_as_if_it_had_run(
        tmp_path, monkeypatch, caplog):
    """molechestra does not retry (F194 decision: an automatic retry hides an
    unstable engine), but then the reported n must be the one ACHIEVED.
    The record stored `runs: 3` over n = 2, and the failure died in a
    LOG.warning."""
    import json

    from molechestra import s05_dock
    from molechestra.errors import StageError

    n = {"i": 0}

    def fake(receptor, ligand, center, box, dp, seed, out):
        n["i"] += 1
        if n["i"] == 2:
            raise StageError("[dock] Err-6:CL_OUT_OF_HOST_MEMORY\n  (detail)")
        out.write_text(_pdbqt(0.0))
        return [-8.5]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path)
    with caplog.at_level("WARNING", logger="molechestra"):
        s05_dock.dock(ctx)

    e = json.loads((ctx.work / "dock_energies.json").read_text())
    assert e["runs_ok"] == 2 and e["runs_failed"] == 1
    assert e["params"]["runs"] == 3          # what was REQUESTED is still there
    assert e["convergence"]["n_runs"] == 2   # what was ACHIEVED
    failure = e["runs_failures"][0]
    assert failure["run"] == 2 and "CL_OUT_OF_HOST_MEMORY" in failure["error"]
    reg = ctx.state.data["stages"]["dock"]["extra"]
    assert (reg["runs"], reg["runs_ok"], reg["runs_failed"]) == (3, 2, 1)
    assert "2 of 3" in caplog.text or "2/3" in caplog.text


def test_f194_without_failures_requested_and_achieved_n_match(tmp_path,
                                                            monkeypatch):
    import json

    from molechestra import s05_dock

    def fake(receptor, ligand, center, box, dp, seed, out):
        out.write_text(_pdbqt(0.0))
        return [-8.5]

    monkeypatch.setattr(s05_dock, "_dock_one", fake)
    ctx = _ctx_dock(tmp_path)
    s05_dock.dock(ctx)
    e = json.loads((ctx.work / "dock_energies.json").read_text())
    assert (e["runs_ok"], e["runs_failed"]) == (3, 0)
    assert e["runs_failures"] == []
