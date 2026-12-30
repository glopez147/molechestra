"""F495: with a RELATIVE `-o`, the `tleap` stage of a membrane system handed
packmol-memgen paths relative to the caller's directory (`sys/complex_tleap.pdb`)
while `run_script` runs the script with cwd=work, so packmol-memgen looked for
`sys/sys/complex_tleap.pdb` and aborted with "the file sys/complex_tleap.pdb
doesn't exist". Seen in the first end-to-end run of an asymmetric bilayer on
the GPU station (RTX 5080; 1AFO, `-o sys`).

The test captures the command that would be run and resolves every path
argument from the directory the script runs in.
"""
from __future__ import annotations

import argparse
import shlex
from pathlib import Path

import pytest

from molechestra import membrane, s09_tleap
from molechestra.context import Ctx


class _Stop(Exception):
    pass


def _args(**kw):
    base = dict(membrane="POPC:CHL1//POPC:POPE:POPS",
                membrane_ratio="4:1//2:1:1", membrane_count=None,
                membrane_preoriented=False, membrane_dist=None,
                membrane_dist_wat=None, membrane_nloop=None,
                membrane_lip_offset=1.2,
                # nothing orients here: PPM3 (the default, F745) and, since F747,
                # memembed run real programs before packing, which these tests
                # do not exercise
                membrane_orient="preoriented")
    base.update(kw)
    return argparse.Namespace(**base)


def test_f495_membrana_con_o_relativo_no_duplica_la_ruta(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = Path("sys")                      # what `-o sys` gives
    work.mkdir()
    (work / "complex_tleap.pdb").write_text("END\n")

    monkeypatch.setattr(membrane, "available_charges",
                        lambda *a, **k: {"POPC": 0, "CHL1": 0, "POPE": 0,
                                         "POPS": -1})
    monkeypatch.setattr(s09_tleap, "_non_standard_charge", lambda ctx: 0)
    seen = {}

    def fake_run_script(text, *, stage, work, name="step", **kw):
        seen["cmd"] = shlex.split(text)
        seen["cwd"] = Path(work)
        raise _Stop

    monkeypatch.setattr(s09_tleap, "run_script", fake_run_script)
    ctx = Ctx(args=_args(), paths=None, state=None, work=work)
    with pytest.raises(_Stop):
        s09_tleap._tleap_membrane(
            ctx, header="", bonds="", pdb_tleap="complex_tleap.pdb", since=0,
            protein_ff="", water="tip3p", gaff="gaff2", salt_mM=150.0,
            cation="Na+", anion="Cl-", has_metals=False, ion_model="126",
            ff_origin=None)

    cmd = seen["cmd"]
    pdb = Path(cmd[cmd.index("--pdb") + 1])
    out = Path(cmd[cmd.index("--output") + 1])
    # run_script runs with cwd=work: that is where relative paths resolve
    run_dir = tmp_path / seen["cwd"]
    in_run_dir = pdb if pdb.is_absolute() else run_dir / pdb
    assert in_run_dir.resolve() == (tmp_path / "sys" / "complex_tleap.pdb").resolve()
    out_run = out if out.is_absolute() else run_dir / out
    assert out_run.resolve().parent == (tmp_path / "sys").resolve()
