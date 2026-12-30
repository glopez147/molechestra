"""F566: a bilayer went into production after 0.5 ns of NPT equilibration.

F546 measured it on two real e2e (1AFO in POPC:CHL1//POPC:POPE:POPS): the
xy area kept falling through the whole production (-459 and -138 A^2/ns).
Amber tutorial 38 (packmol-memgen + Lipid21), whose protocol molechestra's membrane
stages already follow (F521, F545), ends its thermalisation with
08_npt_pbceq.in: NPT without restraints "to equilibrate PBC dimensions",
"completing 5 ns of simulation in NPT" (equi_input.php). LiveCoMS best
practices (Smith, Klauda & Sodt 2019, doi 10.33011/livecoms.1.1.5966): 5-10
ns for a single-component bilayer, 100+ ns for mixtures.

Fix, for --membrane only: one more eq stage after the restrained ramp,
without positional restraints, NPT with the SAME barostat block as md.in
(ntp=3 csurften=3, Lipid21), `--membrane-eq-ns` long (default 5 ns, the
registry). It is a normal eq stage (eqN+1), so its ig, its box-change
restarts (F536/F537) and its -ref chain (F545) come from the same machinery.
A water system does not change.
"""
from __future__ import annotations

import json
import logging
import re

import pytest

from test_f470_continue import _md_inputs

from molechestra import s11_mdinputs as md
from molechestra.defaults import DEFAULTS


def _cntrl(text: str) -> dict:
    out = {}
    for k, v in re.findall(r"(\w+)\s*=\s*([^,\s]+)", text):
        out.setdefault(k, v.strip("'"))
    return out


def test_f566_the_default_is_registered_with_its_source():
    d = DEFAULTS["membrane_eq_ns"]
    assert d.value == 5.0
    assert "tutorial 38" in d.source and "08_npt_pbceq" in d.source
    assert d.flag


def test_f566_membrane_gets_an_unrestrained_npt_stage(tmp_path):
    ctx = _md_inputs(tmp_path, membrane="POPC", engine="pmemd.cuda")
    w = ctx.work
    n = len(md.DEFAULT_EQ_STAGES)
    name = f"eq{n + 1}"
    text = (w / f"{name}.in").read_text()
    c = _cntrl(text)
    assert c["ntr"] == "0"
    assert "restraintmask" not in text
    assert c["nstlim"] == str(round(5000.0 / 0.002))
    # tutorial 38 08_npt_pbceq.in: ntpr = ntwx = 10000 steps of 2 fs
    assert c["ntwx"] == c["ntpr"] == str(round(20.0 / 0.002))
    # the barostat of production, unchanged (Lipid21, F483/F521)
    md_c = _cntrl((w / "md.in").read_text())
    for k in ("ntp", "csurften", "barostat", "taup", "cut", "skinnb"):
        assert c.get(k) == md_c.get(k), k
    assert c["ntp"] == "3" and c["csurften"] == "3"
    # the orchestrator runs it as one more eq stage, after the ramp
    sh = (w / "run_replicas.sh").read_text()
    stages = re.search(r'^EQ_STAGES="([^"]*)"', sh, re.M).group(1).split()
    assert stages[-1] == name and len(stages) == n + 1
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["membrane_eq_ps"] == 5000.0
    assert extra["membrane_eq_stage"] == name
    assert extra["eq_stages"] == list(md.DEFAULT_EQ_STAGES)


def test_f566_the_summary_log_names_the_stage(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="molechestra"):
        _md_inputs(tmp_path, membrane="POPC", engine="pmemd.cuda")
    n = len(md.DEFAULT_EQ_STAGES)
    assert f"then eq{n + 1} = 5000 ps of bilayer equilibration" in caplog.text


def test_f566_the_new_stage_has_its_own_ig_and_restart_seeds(tmp_path):
    ctx = _md_inputs(tmp_path, membrane="POPC", engine="pmemd.cuda")
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    name = extra["membrane_eq_stage"]
    igs = []
    for rep, row in extra["equil_seeds"].items():
        assert name in row
        igs += list(row.values())
        assert len(extra["restart_seeds"][rep][name]) == md.MEMBRANE_BOX_RESTARTS
    chunks = [v for row in extra["chunk_seeds"].values() for v in row.values()]
    restarts = [v for row in extra["restart_seeds"].values()
                for lst in row.values() for v in lst]
    allv = igs + chunks + restarts
    assert len(allv) == len(set(allv))


def test_f566_flag_changes_the_length_and_zero_drops_it(tmp_path, caplog):
    ctx = _md_inputs(tmp_path / "a", membrane="POPC", membrane_eq_ns=2.0)
    name = ctx.state.data["stages"]["md-inputs"]["extra"]["membrane_eq_stage"]
    c = _cntrl((ctx.work / f"{name}.in").read_text())
    assert c["nstlim"] == str(round(2000.0 / 0.002))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        ctx = _md_inputs(tmp_path / "b", membrane="POPC", membrane_eq_ns=0.0)
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["membrane_eq_ps"] == 0.0
    assert extra["membrane_eq_stage"] is None
    n = len(md.DEFAULT_EQ_STAGES)
    assert not (ctx.work / f"eq{n + 1}.in").exists()
    assert "--membrane-eq-ns 0" in caplog.text


def test_f566_negative_length_aborts(tmp_path):
    from molechestra.errors import PreflightError
    with pytest.raises(PreflightError, match="--membrane-eq-ns"):
        _md_inputs(tmp_path, membrane="POPC", membrane_eq_ns=-1.0)


def test_f566_hmr_keeps_the_length_in_time(tmp_path):
    ctx = _md_inputs(tmp_path, membrane="POPC", dt=0.004)
    name = ctx.state.data["stages"]["md-inputs"]["extra"]["membrane_eq_stage"]
    c = _cntrl((ctx.work / f"{name}.in").read_text())
    assert c["nstlim"] == str(round(5000.0 / 0.004))
    assert c["ntwx"] == str(round(20.0 / 0.004))


def test_f566_water_system_has_no_such_stage(tmp_path):
    ctx = _md_inputs(tmp_path, engine="pmemd.cuda", membrane_eq_ns=7.0)
    n = len(md.DEFAULT_EQ_STAGES)
    assert sorted(p.name for p in ctx.work.glob("eq*.in")) == [
        f"eq{i}.in" for i in range(1, n + 1)]
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["membrane_eq_ps"] is None
    assert extra["membrane_eq_stage"] is None


def test_f566_sitecheck_looks_at_the_last_stage_that_ran(tmp_path):
    from molechestra.sitecheck import _n_eq_stages
    ctx = _md_inputs(tmp_path, membrane="POPC")
    assert _n_eq_stages(ctx) == len(md.DEFAULT_EQ_STAGES) + 1
    ctx = _md_inputs(tmp_path / "w")
    assert _n_eq_stages(ctx) == len(md.DEFAULT_EQ_STAGES)


def test_f566_gamd_starts_from_the_bilayer_equilibration(tmp_path):
    ctx = _md_inputs(tmp_path, membrane="POPC", gamd=True)
    name = ctx.state.data["stages"]["md-inputs"]["extra"]["membrane_eq_stage"]
    readme = (ctx.work / "GAMD_README.md").read_text()
    assert f"-c rep1/{name}.rst" in readme


def _methods(d):
    from molechestra.methods import Data, _text
    state = json.loads((d / "state.json").read_text())
    return (" ".join(_text(Data(d, state, "en"), "en")[0]),
            " ".join(_text(Data(d, state, "es"), "es")[0]))


def test_f566_methods_describes_the_stage_with_its_source(tmp_path):
    d = _md_inputs(tmp_path / "m", membrane="POPC").work
    en, es = _methods(d)
    assert "5 ns without positional restraints" in en
    assert "Amber tutorial 38" in en
    assert "5 ns sin restraints posicionales" in es
    # revisor-cientifico: methods must not claim the bilayer IS equilibrated,
    # and the same tutorial says area and thickness settle at > 50 ns
    assert "was then equilibrated" not in en
    assert "> 50 ns" in en and "> 50 ns" in es
    d = _md_inputs(tmp_path / "w").work
    en, _ = _methods(d)
    assert "without positional restraints" not in en


# --------------------------------------------------------------------------- #
# export (F527): the stage is exported too, and a water system does not change #
# --------------------------------------------------------------------------- #
def _f566_extra():
    from test_f527_membrane_export_protocol import F520_EXTRA
    return {**F520_EXTRA, "membrane_eq_ps": 3000.0,
            "membrane_eq_stage": "eq3", "membrane_eq_freq_ps": 20.0}


def test_f566_export_protocol_carries_the_stage(tmp_path):
    from test_f527_membrane_export_protocol import F520_EXTRA, _ctx, _system

    from molechestra.export import _protocol
    (tmp_path / "m").mkdir()
    (tmp_path / "old").mkdir()
    _system(tmp_path / "m", md_extra=_f566_extra())
    p = _protocol(_ctx(tmp_path / "m"), membrane=True)
    assert p["membrane_eq_steps"] == round(3000.0 / 0.002)
    assert p["membrane_eq_freq_steps"] == round(20.0 / 0.002)
    # md-inputs before F566: nothing to export, the AMBER inputs had no stage
    _system(tmp_path / "old", md_extra=F520_EXTRA)
    assert _protocol(_ctx(tmp_path / "old"), membrane=True)[
        "membrane_eq_steps"] == 0


def test_f566_export_openmm_runs_the_stage(tmp_path, monkeypatch):
    from test_f527_membrane_export_protocol import _ctx, _lipid, _system

    from molechestra.export import export
    _system(tmp_path, md_extra=_f566_extra())
    _lipid(monkeypatch, tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    compile(s, "run_md.py", "exec")
    steps = round(3000.0 / 0.002)
    assert f"sim.step({steps})" in s
    assert s.index(f"sim.step({steps})") < s.index("# ---- production")
    assert "3 ns of NPT WITHOUT positional restraints" in (
        tmp_path / "openmm" / "README.md").read_text()


def test_f566_export_gromacs_runs_the_stage(tmp_path):
    from test_f527_membrane_export_protocol import _norm, _pm

    from molechestra.export import _mdps, _run_sh
    g = tmp_path
    p = _pm(membrane_eq_steps=round(3000.0 / 0.002),
            membrane_eq_freq_steps=round(20.0 / 0.002))
    _mdps(g, p, [25.0, 15.0, 5.0])
    _run_sh(g, p, [25.0, 15.0, 5.0])
    d = _norm(g / "eq3.mdp")
    assert d["nsteps"] == str(round(3000.0 / 0.002))
    assert "define" not in d
    assert d["pcoupltype"] == _norm(g / "md.mdp")["pcoupltype"]
    sh = (g / "run_gromacs.sh").read_text()
    assert sh.index("eq2.mdp") < sh.index("eq3.mdp") < sh.index("md.mdp")
    assert "-c eq3.gro" in sh


def test_f566_export_of_a_water_system_is_unchanged(tmp_path):
    from molechestra import export as ex
    p = {"membrane_eq_steps": 0}
    assert ex._openmm_membrane_eq(p) == ""
    assert ex._membrane_eq_line(p) == ""
