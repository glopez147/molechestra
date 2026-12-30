"""F545: in a membrane, every restrained stage takes -ref = its own -c.

Measured on the GPU station (RTX 5080; 1AFO in an asymmetric bilayer,
lip_offset 1.5): eq1 (100 ps NPT) shrinks the box from 135.8 x 135.5 x 94.2
to 126.8 x 126.5 x 79.4 A. eq2 restarted from eq1.rst with `-ref SYS.inpcrd` reloads the
reference coordinates of the ORIGINAL box: RESTRAINT = ************** and
TEMP NaN from step 250; the same eq2 with `-ref eq1.rst` stays at 297.8-300.2
K with RESTRAINT 230-247 kcal/mol (~/scratch_f545ref/f545_ref.log).

Fix, for --membrane only: -ref = the file given as -c, i.e. the restart of
the stage before, in mini2/mini3, heat, every eq stage and every restart
stretch of F536 (stretch k+1 uses the partial restart of stretch k). Sources:
Amber tutorial 38 (equi_input.php: "-c $OLD -r $NEW.restrt -ref $OLD", OLD =
the restart of the previous stage, in every stage) and tutorial 16 ("-c
02_Heat.rst ... -ref 02_Heat.rst"). A water system keeps -ref = the initial
inpcrd. The runs of the script are in test_f535_membrane_runner.py
(test_f545_*), which shares its fake-engine runs.
"""
from __future__ import annotations

import json

from test_f470_continue import _md_inputs


def test_f545_template_switch_only_for_membranes(tmp_path):
    w = (_md_inputs(tmp_path / "w").work / "run_replicas.sh").read_text(
        encoding="utf-8")
    m = (_md_inputs(tmp_path / "m", membrane="POPC").work
         / "run_replicas.sh").read_text(encoding="utf-8")
    assert "\nREF_PREV=0 " in w
    assert "\nREF_PREV=1 " in m
    # the two scripts differ only in the lines molechestra fills in per system
    filled = ("MINI_CPU=", "BOX_RESTARTS=", "RESTART_SEEDS=", "REF_PREV=",
              "IN_DIR=", "EQ_SEEDS=", "CHUNK_SEEDS=",
              # F585: the fresh table and the work dir
              "EQ_SEEDS_FRESH=", "WORK_DIR=",
              # F566: a membrane has one more eq stage (the bilayer one)
              "EQ_STAGES=",
              # F595: the gate config lives next to the .in files (IN_DIR)
              "SITE_GATE_CONF=")
    dw = [x for x in w.splitlines() if not x.startswith(filled)]
    dm = [x for x in m.splitlines() if not x.startswith(filled)]
    assert dw == dm


def _methods(d):
    from molechestra.methods import Data, _text
    state = json.loads((d / "state.json").read_text())
    return (" ".join(_text(Data(d, state, "en"), "en")[0]),
            " ".join(_text(Data(d, state, "es"), "es")[0]))


def test_f545_methods_says_the_reference_was_the_previous_stage(tmp_path):
    """methods must not leave the reader thinking the solute was held to its
    initial pose (F545), and must say the whole minimisation ran on the CPU
    (F535)."""
    for sub, memb in (("m", "POPC"), ("w", None)):
        d = _md_inputs(tmp_path / sub, membrane=memb,
                       engine="pmemd.cuda").work
        en, es = _methods(d)
        if memb:
            assert "the final structure of the stage before" in en
            assert ("cumulative displacement of the solute from the initial "
                    "pose is therefore not bounded by the restraints") in en
            assert "la estructura final del paso anterior" in es
            assert "no esta acotado por los restraints" in es
            assert "except the whole minimisation" in en
        else:
            assert "the final structure of the stage before" not in en
            assert "except the first minimisation" in en
        assert "stretches when restarted" not in en


def test_f545_methods_says_when_a_stage_was_split_into_stretches(tmp_path):
    """IMPORTANT 3 of the review: only when a stage really was split by a
    box-change restart (a 'stretch ... status=box-halt' line in its .prov)."""
    d = _md_inputs(tmp_path, membrane="POPC", engine="pmemd.cuda").work
    rep = d / "rep1"
    rep.mkdir()
    (rep / "eq2.prov").write_text(
        "prmtop x\nstretch 1 ig=1 start_step=0 steps=500 in=eq2.in "
        "out=eq2.t01.out status=box-halt\nstretch 2 ig=2 start_step=500 "
        "steps=500 in=eq2.t02.in out=eq2.t02.out status=complete\n")
    (rep / "eq3.prov").write_text("prmtop x\n")
    en, es = _methods(d)
    assert ("1 equilibration stage(s) were split into stretches when "
            "restarted after a pmemd.cuda box-change halt") in en
    assert "the partial restart of the stretch before" in en
    assert "rep*/eqN.prov (rep1/eq2)" in en
    assert "el restart parcial del tramo anterior" in es
