"""F595: the site gate between the equilibration and the production.

A ligand left out of the positional restraints (`--unrestrained-ligand`,
F446-F449) can leave the pocket during the equilibration, and until now
`run_replicas.sh` went from the last eq stage straight into the production:
the F461 check only said so AFTERWARDS (PROJECT.md §12.27 (c): 7B7G, B11
without a restraint left before the production in 1 of 3 replicas, 0 of 3 in
the control). The project decided on 2026-12-09 to gate it:

  * after the last eq stage of each replica the free ligand is measured with
    the F461 criterion - the same cpptraj input, the same `retention`, the
    same threshold (`site_contacts_retained_min`, project decision of
    2026-11-28) - and the production of a replica where it left, or where it
    could not be measured, is NOT run;
  * the other replicas carry on and the script exits 17 at the end;
  * a relaunch measures again, so a stopped replica never slips into
    production; `molechestra continue` refuses it too;
  * `--no-site-gate` / `SKIP_SITE_GATE=1` turn it off on purpose, said.

The bash tests run run_replicas.sh with a fake engine and a fake cpptraj;
the gate itself is the real `python3 -c ... molechestra.sitecheck.gate_main`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from molechestra import cli, pipeline

RESNAMES = ("ALA",) * 4 + ("NDP", "LIG", "ETH", "WAT")
ETH = RESNAMES.index("ETH") + 1          # residue number of the free ligand

#: the gate finds cpptraj with shutil.which, which on Windows only finds
#: files with a PATHEXT extension: the fake (a bash script) is not found
#: there. These tests run on Linux, where the gate runs for real.
_FAKE_CPPTRAJ_FINDABLE = pytest.mark.skipif(
    sys.platform == "win32",
    reason="shutil.which does not find an extensionless fake cpptraj on "
           "Windows (PATHEXT); run on Linux")

FAKE_MD = (
    '#!/usr/bin/env bash\nset -e\n'
    'while [ $# -gt 0 ]; do\n'
    '  case "$1" in\n'
    '    -i) shift; inp="$1";;\n'
    '    -r) shift; rst="$1"; echo "rst $inp" > "$1";;\n'
    '    -o) shift; echo out > "$1";;\n'
    '    -x) shift; echo nc > "$1";;\n'
    '  esac; shift\n'
    'done\n'
    'echo "$inp $rst" >> "__LOG__"\n')

# writes the writecontacts cpptraj would write: 4 native contacts of the free
# ligand; Frac 0 for the replicas named in FAKE_LEFT (it left), 1 otherwise
FAKE_CPPTRAJ = (
    '#!/usr/bin/env bash\nset -e\n'
    'in=""\n'
    'while [ $# -gt 0 ]; do case "$1" in -i) shift; in="$1";; esac; shift; '
    'done\n'
    'echo "$in" >> "__LOG__"\n'
    'if [ "${FAKE_CPPTRAJ_FAIL:-0}" = "1" ]; then '
    'echo "Error: fake failure"; exit 0; fi\n'
    'grep -o "writecontacts [^ ]*" "$in" | while read -r _w target; do\n'
    '  rep=$(basename "$target"); rep="${rep%%_*}"\n'
    '  frac=1.0000\n'
    '  case " ${FAKE_LEFT:-} " in *" $rep "*) frac=0.0000;; esac\n'
    '  mkdir -p "$(dirname "$target")"\n'
    '  { echo "#  Contact  Nframes  Frac.  Avg  Stdev"\n'
    '    for r in 1 2 3 4; do\n'
    '      echo "  $r :__LIG__@C1_:$r@CA   1   $frac   3.5000   0.0000"\n'
    '    done; } > "$target"\n'
    'done\n')


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _prmtop(path: Path, resnames=RESNAMES) -> Path:
    """A minimal prmtop: only RESIDUE_LABEL, which is what the masks read."""
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG TITLE", "%FORMAT(20a4)", "fake",
             "%FLAG POINTERS", "%FORMAT(10I8)", "       1",
             "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)",
             "".join(f"{r:<4}" for r in resnames),
             "%FLAG RADIUS_SET", "%FORMAT(1a80)", "modified"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _md_inputs(work: Path, *argv, replicas: int = 2, free: bool = True):
    """md-inputs the way the console runs it, on a system folder that holds
    exactly one prmtop and one inpcrd (what run_replicas.sh asks for)."""
    from molechestra.s11_mdinputs import md_inputs
    _prmtop(work / "SYS.prmtop")
    (work / "SYS.inpcrd").write_text("inpcrd\n")
    extra = ["--unrestrained-ligand", "ETH"] if free else []
    args = cli.build_parser().parse_args(
        ["md-inputs", "-o", str(work), "--system-name", "SYS",
         "--prod-ns", "1", "--replicas", str(replicas), "--engine", "fake_md",
         "--extra-ligand", "CCO:ETH", *extra, *argv])
    ctx = pipeline.make_ctx(args)
    pipeline.inherit_args(ctx, ["md-inputs"], who="md-inputs")
    md_inputs(ctx)
    return ctx


def _bins(tmp_path: Path) -> tuple[dict, Path, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    md_log, cp_log = tmp_path / "md_calls.txt", tmp_path / "cpptraj_calls.txt"
    md_log.write_text("")
    cp_log.write_text("")
    (bindir / "fake_md").write_text(
        FAKE_MD.replace("__LOG__", md_log.as_posix()), newline="\n")
    fake_cp = (FAKE_CPPTRAJ.replace("__LOG__", cp_log.as_posix())
               .replace("__LIG__", str(ETH)))
    # both names: a real cpptraj.OMP on the PATH would win over 'cpptraj'
    for name in ("cpptraj", "cpptraj.OMP"):
        (bindir / name).write_text(fake_cp, newline="\n")
    for f in bindir.iterdir():
        f.chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}",
               AMBERHOME=str(tmp_path))
    env.pop("CONDA_PREFIX", None)
    env.pop("SKIP_SITE_GATE", None)
    return env, md_log, cp_log


def _run(work: Path, env: dict, **extra) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(work / "run_replicas.sh"), str(work)],
                          capture_output=True, text=True, check=False,
                          env={**env, **extra})


def _production(md_log: Path) -> set[str]:
    """Replicas whose production the engine was asked to run."""
    out = set()
    for line in md_log.read_text().splitlines():
        if "/md.rst" in line or "/md.0" in line:
            out.add(line.split()[-1].split("/")[-2])
    return out


def _eq_runs(md_log: Path) -> list[str]:
    return [line for line in md_log.read_text().splitlines()
            if "/eq" in line.split()[-1]]


# --------------------------------------------------------------------------- #
# the orchestrator (bash, fake engine + fake cpptraj, real gate)              #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
@_FAKE_CPPTRAJ_FINDABLE
def test_f595_a_ligand_that_left_stops_that_production_only(tmp_path):
    work = tmp_path / "sys"
    _md_inputs(work)
    env, md_log, cp_log = _bins(tmp_path)
    r = _run(work, env, FAKE_LEFT="rep2")
    log = r.stdout + r.stderr
    assert r.returncode == 17, log
    assert _production(md_log) == {"rep1"}, log
    assert not (work / "rep2" / "md.rst").exists()
    # the gate measured both replicas, with the F461 cpptraj input
    assert len(cp_log.read_text().splitlines()) == 2
    s = (work / "site_check" / "site_gate_rep2.in").read_text()
    assert "reference SYS.inpcrd [ini]" in s
    assert "trajin rep2/eq5.rst" in s
    assert f"nativecontacts name sc_ETH :{ETH}&!@/H" in s
    # the log says what was measured, the value, the threshold, its source and
    # what to do
    assert "LEFT THE SITE" in log
    assert "rep2 ETH: in contact with 4 residue(s) in SYS.inpcrd, 0 at " in log
    assert "kept 0%" in log
    assert "<= 10%" in log
    assert "project decision, 2026-11-28" in log
    assert "SKIP_SITE_GATE=1" in log and "What to do" in log
    rec = json.loads((work / "rep2" / "site_gate.json").read_text())
    assert rec["decision"] == "stopped" and rec["verdict"] == "left"
    assert rec["retained_min"] == pytest.approx(0.10)
    assert rec["ligands"]["ETH"]["retained"] == 0.0
    ok = json.loads((work / "rep1" / "site_gate.json").read_text())
    assert ok["decision"] == "allowed" and ok["verdict"] == "in_site"


@pytest.mark.bash
@_FAKE_CPPTRAJ_FINDABLE
def test_f595_a_ligand_that_stayed_goes_into_production(tmp_path):
    work = tmp_path / "sys"
    _md_inputs(work)
    env, md_log, cp_log = _bins(tmp_path)
    r = _run(work, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _production(md_log) == {"rep1", "rep2"}
    assert len(cp_log.read_text().splitlines()) == 2
    assert "production goes ahead" in r.stdout + r.stderr


@pytest.mark.bash
def test_f595_without_an_unrestrained_ligand_there_is_no_gate(tmp_path):
    work = tmp_path / "sys"
    _md_inputs(work, free=False)
    env, md_log, cp_log = _bins(tmp_path)
    r = _run(work, env, FAKE_LEFT="rep1 rep2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _production(md_log) == {"rep1", "rep2"}
    assert cp_log.read_text() == ""
    assert not (work / "rep1" / "site_gate.json").exists()
    assert 'SITE_GATE="none"' in (work / "run_replicas.sh").read_text()


@pytest.mark.bash
@_FAKE_CPPTRAJ_FINDABLE
def test_f595_a_relaunch_measures_again_and_stays_stopped(tmp_path):
    """--no-clean: the eq stages are skipped (their .prov match), the gate is
    NOT: a replica stopped once never reaches production on a relaunch."""
    work = tmp_path / "sys"
    _md_inputs(work, "--no-clean")
    env, md_log, cp_log = _bins(tmp_path)
    assert _run(work, env, FAKE_LEFT="rep2").returncode == 17
    md_log.write_text("")
    cp_log.write_text("")
    r = _run(work, env, FAKE_LEFT="rep2")
    assert r.returncode == 17, r.stdout + r.stderr
    assert not _eq_runs(md_log)                    # equilibration reused
    assert len(cp_log.read_text().splitlines()) == 2   # measured again
    assert "rep2" not in _production(md_log)


@pytest.mark.bash
def test_f595_skipping_the_gate_on_purpose_is_written_down(tmp_path):
    work = tmp_path / "sys"
    _md_inputs(work)
    env, md_log, cp_log = _bins(tmp_path)
    r = _run(work, env, FAKE_LEFT="rep2", SKIP_SITE_GATE="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _production(md_log) == {"rep1", "rep2"}
    assert cp_log.read_text() == ""
    rec = json.loads((work / "rep2" / "site_gate.json").read_text())
    assert rec["decision"] == "skipped"
    assert "SKIP_SITE_GATE" in rec["reason"]
    assert "site gate (F595) OFF" in r.stderr


@pytest.mark.bash
def test_f595_no_site_gate_turns_it_off_in_the_script(tmp_path):
    work = tmp_path / "sys"
    _md_inputs(work, "--no-site-gate")
    assert 'SITE_GATE="off"' in (work / "run_replicas.sh").read_text()
    env, md_log, cp_log = _bins(tmp_path)
    r = _run(work, env, FAKE_LEFT="rep1 rep2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _production(md_log) == {"rep1", "rep2"}
    rec = json.loads((work / "rep1" / "site_gate.json").read_text())
    assert rec["decision"] == "skipped" and "--no-site-gate" in rec["reason"]


@pytest.mark.bash
@_FAKE_CPPTRAJ_FINDABLE
def test_f595_an_unmeasurable_ligand_is_not_a_pass(tmp_path):
    """cpptraj reports an error (and, as cpptraj does, exits 0): the gate
    cannot say whether the ligand stayed, so it does not let it through."""
    work = tmp_path / "sys"
    _md_inputs(work)
    env, md_log, _cp = _bins(tmp_path)
    r = _run(work, env, FAKE_CPPTRAJ_FAIL="1")
    assert r.returncode == 17, r.stdout + r.stderr
    assert _production(md_log) == set()
    assert "could NOT be measured" in r.stdout + r.stderr
    rec = json.loads((work / "rep1" / "site_gate.json").read_text())
    assert rec["decision"] == "stopped" and rec["verdict"] == "unknown"


@pytest.mark.bash
def test_f595_a_python_that_cannot_import_molechestra_is_not_a_pass(tmp_path):
    work = tmp_path / "sys"
    _md_inputs(work)
    env, md_log, _cp = _bins(tmp_path)
    # a python3 that dies before measuring (an ImportError exits 1)
    (tmp_path / "bin" / "python3").write_text(
        "#!/usr/bin/env bash\necho 'ModuleNotFoundError: molechestra' >&2\n"
        "exit 1\n", newline="\n")
    (tmp_path / "bin" / "python3").chmod(0o755)
    r = _run(work, env)
    assert r.returncode == 17, r.stdout + r.stderr
    assert _production(md_log) == set()
    assert "did not run" in r.stderr


# --------------------------------------------------------------------------- #
# md-inputs                                                                    #
# --------------------------------------------------------------------------- #
def test_f595_md_inputs_writes_the_gate_and_what_it_follows(tmp_path):
    work = tmp_path / "sys"
    ctx = _md_inputs(work)
    sh = (work / "run_replicas.sh").read_text()
    assert 'SITE_GATE="on"' in sh
    conf = json.loads((work / "site_gate.conf.json").read_text())
    assert conf["ligands"] == ["ETH"]
    assert conf["check"] == "F461"
    assert conf["topology"]["extra_ligands"] == ["ETH"]
    # the threshold is NOT copied: one number, in defaults.py
    assert "retained_min" not in json.dumps(conf)
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["site_gate"] == "on"


def test_f595_md_inputs_without_a_free_ligand_writes_no_gate(tmp_path):
    work = tmp_path / "sys"
    _md_inputs(work, free=False)
    assert not (work / "site_gate.conf.json").exists()


def test_f595_the_flag_is_part_of_the_identity_of_md_inputs():
    from molechestra.state import STAGE_ARGS
    assert "no_site_gate" in STAGE_ARGS["md-inputs"]


def test_f595_the_help_no_longer_says_the_script_does_not_stop():
    """The text F461 (R2) left: 'run_replicas.sh does NOT stop to let you
    check'. With the gate that sentence is false."""
    h = cli.build_parser().format_help() + "".join(
        a.help or "" for a in cli.build_parser()._actions)
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest == "command")
    helps = " ".join(a.help or "" for a in sub.choices["md-inputs"]._actions)
    assert "does NOT stop to let you check" not in helps + h
    assert "GATES each production" in helps
    assert "--no-site-gate" in helps


# --------------------------------------------------------------------------- #
# the gate itself (python, cpptraj faked)                                      #
# --------------------------------------------------------------------------- #
def _gate_system(tmp_path):
    work = tmp_path / "sys"
    _prmtop(work / "SYS.prmtop")
    (work / "SYS.inpcrd").write_text("x")
    (work / "rep1").mkdir(parents=True)
    (work / "rep1" / "eq5.rst").write_text("eq5")
    conf = {"ligands": ["ETH"],
            "topology": {"lig_resname": "LIG", "cof_resname": "NDP",
                         "extra_protein": [], "extra_ligands": ["ETH"],
                         "require_ligand": True}}
    return work, conf


def _fake(monkeypatch, frac):
    from molechestra import sitecheck
    seen = {}

    def fake(work, cpptraj, name, script):
        seen[name] = script
        target = script.split("writecontacts", 1)[1].split()[0]
        p = Path(work) / target
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#  Contact  Nframes  Frac.  Avg  Stdev\n" + "".join(
            f"  {r} :{ETH}@C1_:{r}@CA   1   {frac:.4f}   3.5   0.0\n"
            for r in range(1, 11)))

    monkeypatch.setattr(sitecheck, "_run_cpptraj", fake)
    return seen


def test_f595_the_gate_uses_the_f461_criterion(tmp_path, monkeypatch):
    from molechestra import sitecheck
    work, conf = _gate_system(tmp_path)
    seen = _fake(monkeypatch, 0.0)
    res = sitecheck.gate(work, config=conf, rep="rep1",
                         rst=work / "rep1" / "eq5.rst",
                         prmtop=work / "SYS.prmtop",
                         inpcrd=work / "SYS.inpcrd", cpptraj="cpptraj")
    assert res["verdict"] == "left" and res["decision"] == "stopped"
    # the environment of F461: protein + cofactor, the same input
    assert f":{ETH}&!@/H :1-4,5&!@/H" in seen["site_gate_rep1"]
    assert res["criterion"] == sitecheck._criterion(work / "SYS.inpcrd")
    _fake(monkeypatch, 1.0)
    res = sitecheck.gate(work, config=conf, rep="rep1",
                         rst=work / "rep1" / "eq5.rst",
                         prmtop=work / "SYS.prmtop",
                         inpcrd=work / "SYS.inpcrd", cpptraj="cpptraj")
    assert res["verdict"] == "in_site" and res["decision"] == "allowed"


def test_f595_a_stale_measurement_is_not_read_as_todays(tmp_path,
                                                        monkeypatch):
    """A cpptraj that writes nothing must not hand back the verdict of the
    previous launch (the natives file of the earlier run is still there)."""
    from molechestra import sitecheck
    work, conf = _gate_system(tmp_path)
    _fake(monkeypatch, 1.0)
    kw = dict(config=conf, rep="rep1", rst=work / "rep1" / "eq5.rst",
              prmtop=work / "SYS.prmtop", inpcrd=work / "SYS.inpcrd",
              cpptraj="cpptraj")
    assert sitecheck.gate(work, **kw)["decision"] == "allowed"
    monkeypatch.setattr(sitecheck, "_run_cpptraj", lambda *a, **k: None)
    res = sitecheck.gate(work, **kw)
    assert res["decision"] == "stopped" and res["verdict"] == "unknown"


def test_f595_a_ligand_missing_from_the_prmtop_is_not_a_pass(tmp_path,
                                                            monkeypatch):
    from molechestra import sitecheck
    work, conf = _gate_system(tmp_path)
    _fake(monkeypatch, 1.0)
    conf["ligands"] = ["ZZZ"]
    res = sitecheck.gate(work, config=conf, rep="rep1",
                         rst=work / "rep1" / "eq5.rst",
                         prmtop=work / "SYS.prmtop",
                         inpcrd=work / "SYS.inpcrd", cpptraj="cpptraj")
    assert res["decision"] == "stopped"
    assert "ZZZ" in res["reason"]


def _record(rep: Path, decision="stopped", verdict="left", rst="eq5.rst"):
    from molechestra import sitecheck
    rec = {"finding": "F595", "rep": rep.name, "rst": f"{rep.name}/{rst}",
           "rst_sha256": sitecheck._sha256(rep / rst),
           "decision": decision, "verdict": verdict}
    (rep / "site_gate.json").write_text(json.dumps(rec))
    return rec


def test_f595_a_stale_gate_record_does_not_stop_anything(tmp_path):
    from molechestra import sitecheck
    rep = tmp_path / "rep1"
    rep.mkdir()
    (rep / "eq5.rst").write_text("eq5")
    _record(rep)
    assert sitecheck.gate_stopped(rep)
    (rep / "eq5.rst").write_text("eq5 redone")    # equilibration redone
    assert sitecheck.gate_stopped(rep) is None
    _record(rep, decision="allowed", verdict="in_site")
    assert sitecheck.gate_stopped(rep) is None


def test_f595_the_site_check_knows_the_gate_stopped_a_replica(tmp_path,
                                                              monkeypatch):
    """F461 afterwards: a replica the gate stopped has no md* and used to be
    reported as 'equilibration may still be running'. The gate record says
    the stage finished and that its production was not run."""
    from molechestra import sitecheck
    from test_f461_site_check import _fake_cpptraj, _system, _topo
    work = _system(tmp_path, n_reps=1)
    _record(work / "rep1")
    _fake_cpptraj(monkeypatch, {"rep1": [(12, r, 0.0) for r in range(1, 11)]})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    rep = res["replicas"]["rep1"]
    assert rep["equilibration_finished"] is True
    assert "caveat" not in rep
    assert rep["production_stopped_by_gate"] is True
    assert "NOT run" in "\n".join(sitecheck.report_lines(res))


# --------------------------------------------------------------------------- #
# molechestra continue (F471)                                                       #
# --------------------------------------------------------------------------- #
def test_f595_continue_refuses_a_replica_the_gate_stopped(tmp_path):
    from molechestra.errors import PreflightError
    from test_f470_continue import (_continue, _ctx, _finished_chunks,
                                    _md_inputs as _md_inputs_470)
    _md_inputs_470(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    rep2 = tmp_path / "rep2"
    (rep2 / "eq5.rst").write_text("eq5")
    _record(rep2)
    with pytest.raises(PreflightError, match="site gate STOPPED"):
        _continue(_ctx(tmp_path, add_ns=10.0))
    seg = _continue(_ctx(tmp_path, add_ns=10.0, no_site_gate=True))
    assert (seg / "continue.sh").exists()


def test_f595_continue_by_path_refuses_the_eq_rst_of_a_stopped_replica(
        tmp_path):
    from molechestra.errors import PreflightError
    from test_f470_continue import INPCRD, PRMTOP, _continue, _ctx
    src = tmp_path / "old" / "rep1"
    src.mkdir(parents=True)
    (src / "eq5.rst").write_bytes(INPCRD.read_bytes())
    _record(src)
    with pytest.raises(PreflightError, match="site gate STOPPED"):
        _continue(_ctx(tmp_path / "seg", add_ns=10.0, prmtop=str(PRMTOP),
                       rst=[str(src / "eq5.rst")]))


# --------------------------------------------------------------------------- #
# scientific review of 2026-12-09                                              #
# --------------------------------------------------------------------------- #
def test_f595_a_copy_without_contacts_is_not_let_through(tmp_path,
                                                         monkeypatch):
    """Two copies of ETH; only one has native contacts and it stayed. The
    other one was never judged: that is not a pass."""
    from molechestra import sitecheck
    work, conf = _gate_system(tmp_path)
    _prmtop(work / "SYS.prmtop", RESNAMES + ("ETH",))
    _fake(monkeypatch, 1.0)
    res = sitecheck.gate(work, config=conf, rep="rep1",
                         rst=work / "rep1" / "eq5.rst",
                         prmtop=work / "SYS.prmtop",
                         inpcrd=work / "SYS.inpcrd", cpptraj="cpptraj")
    assert res["decision"] == "stopped"
    assert "no contact in the starting geometry" in res["reason"]
    assert "relaunch will not change it" in "\n".join(
        sitecheck._gate_what_to_do(res))


def test_f595_the_advice_does_not_promise_the_restraint_keeps_it():
    from molechestra import sitecheck
    txt = "\n".join(sitecheck._gate_what_to_do({"verdict": "left"}))
    assert "to keep it in the site" not in txt
    assert "does not promise it stays" in txt


@pytest.mark.bash
@_FAKE_CPPTRAJ_FINDABLE
def test_f595_a_production_already_started_is_not_cut_halfway(tmp_path):
    """Chunks run before the gate existed (or with SKIP_SITE_GATE=1): the
    gate sits BEFORE production, it does not truncate one under way."""
    work = tmp_path / "sys"
    _md_inputs(work, "--chunk-ns", "0.5")
    env, md_log, cp_log = _bins(tmp_path)
    assert _run(work, env, SKIP_SITE_GATE="1").returncode == 0
    (work / "rep1" / "md.002.rst").unlink()
    md_log.write_text("")
    r = _run(work, env, FAKE_LEFT="rep1 rep2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert cp_log.read_text() == ""
    assert "already started" in r.stdout
    assert any("rep1/md.002.rst" in line
               for line in md_log.read_text().splitlines())


def test_f595_md_inputs_says_when_the_gate_misses_the_cofactor(tmp_path,
                                                               caplog):
    from molechestra.state import State
    work = tmp_path / "sys"
    work.mkdir()
    st = State(work)
    st.data.setdefault("stages", {})["assemble"] = {
        "extra": {"cofactor_lib_resname": "NDP"}}
    st.save()
    with caplog.at_level("WARNING", logger="molechestra"):
        _md_inputs(work)
    assert "protein ONLY" in caplog.text
