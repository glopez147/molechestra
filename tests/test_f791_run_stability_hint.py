"""F791: the closing line of `molechestra run` sent the user to look for GMAX in
rep*/md.out "during the heating". GMAX is printed only by the minimisations
(mini*.out, next to the topology); heat.out and md.out never carry it
(e2e of 2026-12-17: 0 lines with GMAX in heat.out and md.out, 52 in mini3.out).
"""
from __future__ import annotations

import argparse
import logging
import subprocess

from molechestra import run_md as run_md_mod
from molechestra.context import Ctx
from molechestra.paths import Paths
from molechestra.state import State


def _ctx(work):
    (work / "SYS.prmtop").write_text("")
    (work / "SYS.inpcrd").write_text("")
    (work / "run_replicas.sh").write_text("#!/bin/bash\n")
    args = argparse.Namespace(engine="sander", systems=[str(work)],
                              regen_inputs=False)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def test_f791_run_points_to_gmax_in_the_minimisation(tmp_path, monkeypatch,
                                                     caplog):
    monkeypatch.setattr(run_md_mod, "which", lambda exe: "/usr/bin/" + exe)
    monkeypatch.setattr(
        run_md_mod, "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    caplog.set_level(logging.INFO, logger="molechestra")
    run_md_mod.run_md(_ctx(tmp_path))
    done = [r.getMessage() for r in caplog.records
            if "MD finished" in r.getMessage()]
    assert len(done) == 1
    assert "GMAX during the heating" not in done[0]
    assert "mini*.out" in done[0] and "GMAX" in done[0]
