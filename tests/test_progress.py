"""Readable progress on the console (asked for by the project, 2026-10-13).

The console showed every full command and EVERY output line of the tools
(thousands with pdb2pqr/tleap/MCPB), with no stage counter or timings, and the
long QM steps stayed silent for hours. Now:
  * each stage opens with [i/n], what it does and the time, and closes with how
    long it took;
  * the raw tool output goes to the file log (and to the console only with
    --verbose);
  * long calculations give a periodic "heartbeat" with the real progress when
    it can be read (optimisation step, gradients done).
"""
from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from molechestra import progress


@pytest.mark.parametrize("secs,text", [(3.2, "3 s"), (59, "59 s"),
                                       (61, "1 min 01 s"), (3725, "1 h 02 min")])
def test_readable_duration(secs, text):
    assert progress.duration(secs) == text


def test_every_stage_has_a_description():
    from molechestra import STAGES
    assert set(progress.DESCRIPTION) >= set(STAGES)
    assert all(progress.DESCRIPTION[s] for s in STAGES)


def test_heartbeat_reports_while_running_and_shows_the_detail(caplog):
    with caplog.at_level(logging.INFO, logger="molechestra"):
        with progress.heartbeat("optimisation", every=0.05,
                                detail=lambda: "step 12"):
            time.sleep(0.25)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("optimisation" in m and "still going" in m and "step 12" in m
               for m in msgs)


def test_a_failing_detail_does_not_break_the_heartbeat(caplog):
    def broken():
        raise OSError("no file yet")
    with caplog.at_level(logging.INFO, logger="molechestra"):
        with progress.heartbeat("esp", every=0.05, detail=broken):
            time.sleep(0.15)
    assert any("esp" in r.getMessage() for r in caplog.records)


@pytest.mark.bash
def test_raw_tool_output_does_not_go_to_the_console(tmp_path,
                                                                caplog):
    from molechestra import shell
    with caplog.at_level(logging.DEBUG, logger="molechestra"):
        shell.run_script("echo LINEA_CRUDA", stage="t", work=tmp_path,
                         name="p", tag="herr")
    raw = [r for r in caplog.records if "LINEA_CRUDA" in r.getMessage()]
    assert raw and all(r.levelno == logging.DEBUG for r in raw)
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("herr" in m for m in info)            # it says WHAT runs
    assert not any(m.startswith("$ ") for m in info)  # the command, to the file


OPT_OUT = """
	   Step    Total Energy     Delta E     Max Force     RMS Force      Max Disp      RMS Disp
	   ---------------------------------------------------------------------------------------------- ~
	     1   -2772.31200000   -2.77e+03      1.20e-02      3.10e-03 o    1.50e-01      4.00e-02      ~
	   ---------------------------------------------------------------------------------------------- ~
	   Step    Total Energy     Delta E     Max Force     RMS Force      Max Disp      RMS Disp
	   153   -2772.33252696   -1.17e-06 o    4.34e-05 *    1.20e-05 *    8.48e-03      1.66e-03    ~
"""


def test_optimisation_progress(tmp_path):
    (tmp_path / "opt.psi4.out").write_text(OPT_OUT)
    (tmp_path / "opt.stdout").write_text(
        "opt: not converged in 200 steps; restart 1/2 from the last geometry\n")
    txt = progress.opt_progress(tmp_path)
    assert "step 153" in txt and "-2772.33253" in txt and "4.3e-05" in txt
    assert "restart 1" in txt


def test_gradient_progress(tmp_path):
    for i, n in ((0, 3), (1, 2)):
        d = tmp_path / f"grads{i}"
        d.mkdir()
        (d / f"grads{i}.psi4.out").write_text("  -Total Gradient:\n" * n)
    assert progress.gradient_progress(tmp_path, 42) == "5/42 gradients"


def test_all_numbers_the_stages_and_says_how_long_they_took(monkeypatch, caplog,
                                                      tmp_path):
    from molechestra import pipeline
    from molechestra.state import State
    monkeypatch.setattr(pipeline, "should_skip", lambda s, c: s == "ligprep")
    monkeypatch.setattr(pipeline, "run_stage", lambda s, c: None)
    # smiles: since F166, 'all' with ligprep in the plan requires it up front
    ctx = SimpleNamespace(args=SimpleNamespace(from_stage=None,
                                               to_stage="recprep",
                                               smiles="CCO"),
                          work=tmp_path,
                          # F496: run_all records the plan in state.json
                          state=State(tmp_path))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        pipeline.run_all(ctx)
    msgs = "\n".join(r.getMessage() for r in caplog.records)
    assert "[1/4] separate" in msgs and "[4/4] recprep" in msgs
    assert "[3/4] ligprep" in msgs and "already done" in msgs
    assert "finished in" in msgs and "Done: 4 stages" in msgs
