"""F546/F605: every way a bilayer reaches production or results gets the
area plateau check of F567.

F546 asked for (b) a drift check of the bilayer area and/or a longer membrane
equilibration with a source. F566 added the equilibration stage
(`--membrane-eq-ns`, default 5 ns, Amber tutorial 38) and F567 the plateau
check in `analyze`. This file covers the paths around them:

* `--membrane-eq-ns 0` (no bilayer stage): `analyze` still checks the last eq
  stage and the production, and SAYS that the stage was skipped (log and
  SUMMARY);
* F605: a bilayer with no md-inputs record in the work dir (a `continue
  --prmtop X --rst Y -o seg` segment, an OpenMM export analysed after
  converting the DCD, or trajectories from anywhere with `--prmtop`) was NOT
  checked at all: `check_work` only looked at state.json and returned None,
  silently. The bilayer is now recognised in the prmtop with the same rule as
  `continue` (F482: two or more Lipid21 codes; one alone is not a bilayer).
"""
from __future__ import annotations

import json
import logging
import random

from test_f567_bilayer_plateau import _ar1, _membrane_work, write_nc

from molechestra.analysis import bilayer


def _prmtop(path, labels):
    lines = ["%VERSION  VERSION_STAMP = V0001.000", "%FLAG RESIDUE_LABEL",
             "%FORMAT(20a4)"]
    for i in range(0, len(labels), 20):
        lines.append("".join(f"{x:<4}" for x in labels[i:i + 20]))
    path.write_text("\n".join(lines) + "\n")
    return path


def _drifting_production(rep, rng):
    prod = _ar1(500, 0.5, 30.0, rng, mean=8000.0, slope=-138.0 * 0.002)
    import math
    write_nc(rep / "md.001.nc", [2.0 * i for i in range(len(prod))],
             [(math.sqrt(a), math.sqrt(a), 80.0) for a in prod])
    return rep / "md.001.nc"


# --------------------------------------------------------------------------- #
# (a) the equilibration exists, with its default and its source (F566)          #
# --------------------------------------------------------------------------- #
def test_f605_membrane_equilibration_has_a_default_with_source():
    from molechestra.defaults import DEFAULTS
    d = DEFAULTS["membrane_eq_ns"]
    assert d.value == 5.0
    assert "tutorial" in d.source.lower() and "38" in d.source


# --------------------------------------------------------------------------- #
# (c) --membrane-eq-ns 0: still checked, and said                              #
# --------------------------------------------------------------------------- #
def test_f605_eq_ns_zero_still_checks_and_says_the_stage_was_skipped(
        tmp_path, caplog):
    rng = random.Random(11)
    eq = _ar1(250, 0.5, 30.0, rng, mean=8000.0, slope=-138.0 * 0.02)
    w = _membrane_work(tmp_path, eq)
    st = json.loads((w / "state.json").read_text())
    ex = st["stages"]["md-inputs"]["extra"]
    ex["eq_stages"] = [5.0, 2.0, 0.0]          # eq3 = the last ramp stage
    ex["membrane_eq_ps"] = None
    ex["membrane_eq_stage"] = None
    (w / "state.json").write_text(json.dumps(st))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        res = bilayer.check_work(w, prmtop=None,
                                 trajs=[[w / "rep1" / "md.nc"]])
    assert res is not None and res["stage"] == "eq3"
    assert res["replicas"]["rep1"]["equilibration"]["verdict"] == "drift"
    assert "--membrane-eq-ns 0" in res["note"]
    assert "--membrane-eq-ns 0" in "\n".join(bilayer.report_lines(res))
    # visible in the log too, not only in SUMMARY.md
    assert "--membrane-eq-ns 0" in caplog.text


# --------------------------------------------------------------------------- #
# F605: no md-inputs record -> the prmtop decides                              #
# --------------------------------------------------------------------------- #
def test_f605_foreign_continue_segment_of_a_bilayer_is_checked(
        tmp_path, caplog):
    seg = tmp_path / "seg"
    rep = seg / "rep1"
    rep.mkdir(parents=True)
    # what 'continue --prmtop X --rst Y -o seg' leaves: a continue record,
    # no md-inputs
    (seg / "state.json").write_text(json.dumps({"version": 1, "stages": {
        "continue": {"extra": {"mode": "foreign", "segment": 1}}}}))
    top = _prmtop(seg / "sys.prmtop",
                  ["PA", "PC", "OL"] * 4 + ["CHL"] * 2 + ["WAT"] * 6)
    nc = _drifting_production(rep, random.Random(12))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        res = bilayer.check_work(seg, prmtop=top, trajs=[[nc]])
    assert res is not None, "a bilayer without md-inputs was not checked"
    assert res["stage"] is None
    assert res["replicas"]["rep1"]["production"]["verdict"] == "drift"
    assert "equilibration" not in res["replicas"]["rep1"]
    assert "md-inputs" in res["note"] and "production" in res["note"]
    assert "WARNING" in caplog.text


def test_f605_trajectories_from_anywhere_are_checked(tmp_path):
    rep = tmp_path / "rep1"
    rep.mkdir()
    top = _prmtop(tmp_path / "sys.prmtop", ["PA", "PE", "OL"] * 3)
    nc = _drifting_production(rep, random.Random(13))
    res = bilayer.check_work(tmp_path, prmtop=top, trajs=[[nc]])
    assert res is not None
    assert res["replicas"]["rep1"]["production"]["verdict"] == "drift"


def test_f605_one_lipid21_code_alone_is_not_a_bilayer(tmp_path):
    # the rule of 'continue' (F482): PC alone is also phosphocholine
    rep = tmp_path / "rep1"
    rep.mkdir()
    top = _prmtop(tmp_path / "sys.prmtop", ["ALA", "PC", "WAT"])
    nc = _drifting_production(rep, random.Random(14))
    assert bilayer.check_work(tmp_path, prmtop=top, trajs=[[nc]]) is None


def test_f605_a_water_system_recorded_by_md_inputs_is_not_checked(tmp_path):
    # md-inputs said 'no membrane': the record wins over the prmtop
    (tmp_path / "state.json").write_text(json.dumps({"version": 1, "stages": {
        "md-inputs": {"extra": {"membrane": False}}}}))
    top = _prmtop(tmp_path / "sys.prmtop", ["PA", "PC", "OL"])
    assert bilayer.check_work(tmp_path, prmtop=top, trajs=[]) is None


def test_f605_continue_and_the_check_share_the_bilayer_rule():
    from molechestra import membrane
    assert membrane.is_bilayer({"PC": 4, "PA": 4, "OL": 4})
    assert not membrane.is_bilayer({"PC": 1})
    assert not membrane.is_bilayer({})


# --------------------------------------------------------------------------- #
# export: the README says where the check is                                   #
# --------------------------------------------------------------------------- #
def test_f605_export_readme_of_a_bilayer_points_to_the_plateau_check(
        tmp_path, monkeypatch):
    from test_f527_membrane_export_protocol import _ctx, _lipid, _system
    from test_f566_membrane_equilibration import _f566_extra

    from molechestra.export import export
    _system(tmp_path, md_extra=_f566_extra())
    _lipid(monkeypatch, tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    txt = (tmp_path / "openmm" / "README.md").read_text()
    assert "F567" in txt and "plateau" in txt
    assert "molechestra analyze" in txt
