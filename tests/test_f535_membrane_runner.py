"""F535-F538 and F545: robustness of run_replicas.sh for membrane systems.

* F535: the whole minimisation (mini1-3) of a membrane runs on the CPU
  engine, as Amber tutorial 38 (packmol-memgen + Lipid21, equi_input) does:
  "all of which I personally run in CPUs ... chances of things failing in the
  minimization step are, from higher to lower likelihood,
  pmemd.cuda>pmemd.MPI>pmemd>sander". No CPU engine -> abort, never the GPU.
* F536: an eq stage that pmemd.cuda halts with "Periodic box dimensions have
  changed too much from their initial values" is continued from its last
  restart (what the message itself says to do), in stretches, up to a cap.
  How far a halted stretch got is the TIME OF ITS RESTART (pmemd does not
  flush the .out: Amber 26 manual, mdout_flush_interval); the .out is a lower
  bound. NaN/'*****' = the system blew up: never restarted.
* F537: every stretch has its own ig (molechestra/seeds.py), recorded.
* F538: the .prov lists the stretches.
* F545: in a membrane every restrained stage takes -ref = its own -c.

The tests run the real script with a fake engine. It writes a .out in the
format the script reads (NSTEP/TIME(PS) lines, final averages, 'Final
Performance Info') and an ASCII restart that molechestra.restart.read accepts
(NATOM 1: coordinates, velocities, box), all in ONE awk call per engine call
(the bash/awk process start-up is what costs time on Windows). The runs that
several tests look at are module fixtures.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_f470_continue import INPCRD, PRMTOP, _md_inputs

from molechestra import s11_mdinputs as mdi
from molechestra import seeds as seed_rule

BOX_MSG = ("ERROR: Calculation halted.  Periodic box dimensions have changed "
           "too much from their initial values.")

#: three eq stages of 3 ps (1500 steps, ntwr 500): enough for every case;
#: F566: a membrane adds the unrestrained bilayer stage (eq4), 2 ps here
SMALL = {"eq_stages": "5,1,0", "eq_ps": 9.0, "membrane_eq_ns": 0.002}

# HALTS file: "<-i suffix> <step> [lag|nan|badrst|skew]"
#   lag    the .out is not flushed: no begin line, no NSTEP line
#   nan    the last print and the restart carry NaN
#   badrst the restart time is unreadable
#   skew   the restart time is not at a restart write
FAKE = r'''#!/usr/bin/env bash
set -e
me=$(basename "$0")
echo "$me $*" >> "$FAKE_CALLS"
n=$(wc -l < "$FAKE_CALLS")
in=""; out=""; cin=""; rst=""; nc=""
while [ $# -gt 0 ]; do
  case "$1" in -i) shift; in="$1";; -o) shift; out="$1";; -c) shift; cin="$1";;
  -r) shift; rst="$1";; -x) shift; nc="$1";; esac; shift
done
[ -n "$nc" ] && echo nc > "$nc"
halt=""; mode=""
if [ -f "$FAKE_HALTS" ]; then
  while read -r pat step md; do
    case "$in" in *"$pat") halt="$step"; mode="$md"; hp="$pat $step${md:+ $md}"; break;; esac
  done < "$FAKE_HALTS"
  if [ -n "$halt" ]; then
    grep -v -x -F "$hp" "$FAKE_HALTS" > "$FAKE_HALTS.new" || true
    mv "$FAKE_HALTS.new" "$FAKE_HALTS"
  fi
fi
fail=0
if [ -n "${FAKE_FAIL:-}" ]; then case "$in" in *"$FAKE_FAIL") fail=1;; esac; fi
awk -v n="$n" -v halt="$halt" -v mode="$mode" -v fail="$fail" \
    -v out="$out" -v rst="$rst" -v cin="$cin" '
function num(key,   t) {
  if (!match(text, "(^|[ ,])" key " *= *[0-9.]+")) return ""
  t = substr(text, RSTART, RLENGTH); sub(/.*= */, "", t); return t + 0
}
function wrst(t, bad) {
  printf "fake %d\n%5d%15.7E\n", n, 1, t > rst
  printf "%12s%12.7f%12.7f%12.7f%12.7f%12.7f\n", (bad ? "NaN" : "1.0000000"), 1, 1, 0.1, 0.1, 0.1 > rst
  printf "%12.7f%12.7f%12.7f%12.7f%12.7f%12.7f\n", 30, 30, 30, 90, 90, 90 > rst
  close(rst)
}
{ text = text " " $0 }
END {
  nstlim = num("nstlim"); ntwr = num("ntwr"); dt = num("dt"); imin = num("imin")
  begin = 0
  if (cin != "" && (getline l1 < cin) > 0 && l1 ~ /^fake/ && (getline l2 < cin) > 0) {
    split(l2, f, " "); begin = f[2] + 0
  }
  if (imin == 1) { print "out" > out; wrst(begin, 0); exit 0 }
  last = (halt == "" ? nstlim : halt + 0)
  if (mode != "lag") {
    printf "     nstlim  = %d, nscm    =      5000\n", nstlim > out
    printf " begin time read from input coords = %.4f ps\n", begin > out
  }
  for (s = ntwr; s <= last; s += ntwr) {
    t = begin + s * dt
    bad = (mode == "nan" && s + ntwr > last)
    if (mode != "lag")
      printf " NSTEP = %d   TIME(PS) = %.4f  TEMP(K) = %s  PRESS =    -1.6\n", s, t, (bad ? "NaN" : "300.00") > out
    if (mode == "skew" && s + ntwr > last) t += 0.3 * ntwr * dt
    if (mode == "badrst" && s + ntwr > last) { printf "fake %d\n    1  garbage\n", n > rst; close(rst) }
    else wrst(t, bad)
  }
  if (halt != "") { print "__BOX_MSG__"; exit 255 }
  if (fail) { print "cudaFree: some other failure" > "/dev/stderr"; exit 3 }
  t = begin + nstlim * dt
  print "      A V E R A G E S   O V E R      10 S T E P S" > out
  printf " NSTEP = %d   TIME(PS) = %.4f  TEMP(K) =   300.00  PRESS =    -1.6\n", nstlim, t > out
  print "|  Final Performance Info:" > out
  wrst(t, 0)
}' "$in"
'''.replace("__BOX_MSG__", BOX_MSG)


class _Run:
    def __init__(self, tmp_path: Path, engines=("pmemd.cuda", "sander"),
                 **md_extra):
        md_extra.setdefault("engine", "pmemd.cuda")
        md_extra.setdefault("replicas", 1)
        md_extra.setdefault("prod_ns", 0.002)
        for k, v in SMALL.items():
            md_extra.setdefault(k, v)
        self.tmp_path = tmp_path
        self.ctx = _md_inputs(tmp_path / "work", **md_extra)
        self.out = self.ctx.work
        self.system = tmp_path / "sys"
        self.system.mkdir()
        shutil.copy(PRMTOP, self.system / "SYS.prmtop")
        shutil.copy(INPCRD, self.system / "SYS.inpcrd")
        bindir = tmp_path / "bin"
        bindir.mkdir()
        for e in engines:
            f = bindir / e
            f.write_text(FAKE, newline="\n")
            f.chmod(0o755)
        self.calls_file = tmp_path / "calls.txt"
        self.halts = tmp_path / "halts.txt"
        self.env = dict(os.environ,
                        PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}",
                        FAKE_CALLS=self.calls_file.as_posix(),
                        FAKE_HALTS=self.halts.as_posix())

    def halt(self, *specs):
        """('rep1/eq2.in', 750[, mode]): the next call whose -i ends so halts
        on the box at that step."""
        self.halts.write_text("".join(" ".join(map(str, p)) + "\n"
                                      for p in specs), newline="\n")

    def __call__(self, **env):
        self.result = subprocess.run(
            ["bash", str(self.out / "run_replicas.sh"), str(self.system)],
            capture_output=True, text=True, check=False,
            env=dict(self.env, **env))
        return self.result

    def calls(self) -> list[str]:
        return (self.calls_file.read_text().splitlines()
                if self.calls_file.exists() else [])

    def rep(self, name: str) -> Path:
        return self.system / "rep1" / name


def _ok(r):
    assert r.returncode == 0, r.stdout + r.stderr


def _call(calls: list[str], inp: str) -> str:
    found = [c for c in calls if re.search(rf" -i \S*{re.escape(inp)} ", c)]
    assert found, (inp, calls)
    return found[0]


def _flag(call: str, flag: str) -> str:
    m = re.search(rf" {flag} (\S+)", call)
    return m.group(1) if m else ""


def _steps(work: Path, stage: str) -> tuple[int, int]:
    text = (work / f"{stage}.in").read_text(encoding="utf-8")
    return (int(re.search(r"nstlim=(\d+)", text).group(1)),
            int(re.search(r"ntwr=(\d+)", text).group(1)))


def _drop_production(run):
    for p in (run.system / "rep1").glob("md.*"):
        p.unlink()
    run.calls_file.write_text("")


# --------------------------------------------------------------------------- #
# shared runs                                                                  #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def memb(tmp_path_factory):
    """A membrane whose eq2 halts on the box between two restart writes."""
    run = _Run(tmp_path_factory.mktemp("memb"), membrane="POPC")
    nstlim, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", ntwr + ntwr // 2))
    run()
    run.nstlim, run.ntwr = nstlim, ntwr
    return run


@pytest.fixture(scope="module")
def water(tmp_path_factory):
    """A water system whose eq2 halts on the box: not restarted."""
    run = _Run(tmp_path_factory.mktemp("water"))
    _, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", ntwr))
    run()
    return run


# --------------------------------------------------------------------------- #
# F535: minimisation on the CPU                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_f535_membrane_minimises_mini1_to_mini3_on_the_cpu(memb):
    _ok(memb.result)
    calls = memb.calls()
    for m in ("mini1.in", "mini2.in", "mini3.in"):
        assert _call(calls, m).split()[0] == "sander", m
    assert _call(calls, "rep1/heat.in").split()[0] == "pmemd.cuda"
    assert "minimisation mini1-3: sander" in memb.result.stdout


@pytest.mark.bash
def test_f535_water_system_keeps_mini2_mini3_on_the_gpu(water):
    calls = water.calls()
    assert _call(calls, "mini1.in").split()[0] == "sander"
    assert _call(calls, "mini2.in").split()[0] == "pmemd.cuda"
    assert _call(calls, "mini3.in").split()[0] == "pmemd.cuda"


@pytest.mark.bash
def test_f535_membrane_without_a_cpu_engine_aborts_with_instructions(tmp_path):
    run = _Run(tmp_path, engines=("pmemd.cuda",), membrane="POPC")
    r = run()
    assert r.returncode == 10, r.stdout + r.stderr
    assert "tutorial 38" in r.stderr and "MINI1_ENGINE" in r.stderr
    assert run.calls() == []


def test_f535_template_fills_mini_cpu_only_for_membranes(tmp_path):
    w = _md_inputs(tmp_path / "w").work
    m = _md_inputs(tmp_path / "m", membrane="POPC").work
    water = (w / "run_replicas.sh").read_text(encoding="utf-8")
    memb = (m / "run_replicas.sh").read_text(encoding="utf-8")
    assert "\nMINI_CPU=0 " in water and "\nBOX_RESTARTS=0 " in water
    assert "\nMINI_CPU=1 " in memb
    assert f"\nBOX_RESTARTS={mdi.MEMBRANE_BOX_RESTARTS} " in memb
    for text in (water, memb):
        assert not re.search(r"__[A-Z_]+__", text)


# --------------------------------------------------------------------------- #
# F536-F538: restart after a box-change halt                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_f536_box_halt_restarts_the_stage_from_its_last_restart(memb):
    _ok(memb.result)
    nstlim, ntwr = memb.nstlim, memb.ntwr
    assert memb.rep("eq2.rst").is_file()
    assert memb.rep("eq2.t01.out").is_file()
    assert not memb.rep("eq2.out").exists()
    assert memb.rep("eq2.t01.rst.partial").is_file()
    t02 = memb.rep("eq2.t02.in").read_text(encoding="utf-8")
    left = nstlim - ntwr
    assert f"nstlim={left}" in t02
    # F537: its own ig, the one of the table
    rec = json.loads((memb.out / "state.json").read_text())["stages"][
        "md-inputs"]["extra"]["restart_seeds"]
    assert f"ig={rec['rep1']['eq2'][0]}," in t02
    eq2_ig = re.search(r"ig=(\d+)", memb.rep("eq2.in").read_text()).group(1)
    assert eq2_ig != str(rec["rep1"]["eq2"][0])
    c = _call(memb.calls(), "rep1/eq2.t02.in")
    assert _flag(c, "-c") == "rep1/eq2.t01.rst.partial"
    # F538: the .prov lists the stretches
    prov = memb.rep("eq2.prov").read_text()
    assert (f"stretch 1 ig={eq2_ig} start_step=0 steps={ntwr} "
            "in=eq2.in out=eq2.t01.out status=box-halt") in prov
    assert (f"stretch 2 ig={rec['rep1']['eq2'][0]} start_step={ntwr} "
            f"steps={left}") in prov and "status=complete" in prov
    assert "eq2 complete in 2 stretches" in memb.result.stdout
    assert _flag(_call(memb.calls(), "rep1/eq3.in"), "-c") == "rep1/eq2.rst"


@pytest.mark.bash
def test_f536_a_finished_stage_with_stretches_is_skipped_on_relaunch(tmp_path):
    """...and MINOR 4: the records carry the -ref mode and the minimisation
    engines, so a minimisation run with other engines is never reused."""
    run = _Run(tmp_path, membrane="POPC", prod_ns=0.004, chunk_ns=0.002)
    _, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", ntwr + 1))
    _ok(run())
    _drop_production(run)
    r = run()
    _ok(r)
    assert "eq2 already done -> skipped" in r.stdout
    assert not any(" -i rep1/eq" in c for c in run.calls())
    assert "ref prev" in run.rep("eq2.prov").read_text()
    mini = (run.system / "mini3.prov").read_text()
    assert "engines sander sander sander" in mini and "ref prev" in mini
    _drop_production(run)
    r = run(MINI1_ENGINE="same")
    _ok(r)
    assert "minimisation redone" in r.stdout
    assert _call(run.calls(), "mini2.in").split()[0] == "pmemd.cuda"


@pytest.mark.bash
def test_f536_halt_before_the_first_restart_retries_from_the_same_coords(
        tmp_path):
    run = _Run(tmp_path, membrane="POPC")
    nstlim, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", ntwr - 1))
    _ok(run())
    assert not run.rep("eq2.t01.rst.partial").exists()
    assert f"nstlim={nstlim}" in run.rep("eq2.t02.in").read_text()
    c = _call(run.calls(), "rep1/eq2.t02.in")
    assert _flag(c, "-c") == "rep1/eq1.rst"


@pytest.mark.bash
def test_f536_the_restart_time_wins_over_a_lagging_out(tmp_path):
    """IMPORTANT 1 of the review: pmemd does not flush the .out (Amber 26
    manual, mdout_flush_interval = 300 s), so it can say nothing while the
    restart is at step 2*ntwr. The restart is used, never deleted."""
    run = _Run(tmp_path, membrane="POPC")
    nstlim, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", 2 * ntwr, "lag"))
    _ok(run())
    assert run.rep("eq2.t01.rst.partial").is_file()
    assert f"nstlim={nstlim - 2 * ntwr}" in run.rep("eq2.t02.in").read_text()
    c = _call(run.calls(), "rep1/eq2.t02.in")
    assert _flag(c, "-c") == "rep1/eq2.t01.rst.partial"
    assert f"steps={2 * ntwr} in=eq2.in" in run.rep("eq2.prov").read_text()


@pytest.mark.bash
def test_f536_an_unreadable_restart_time_aborts(tmp_path):
    run = _Run(tmp_path, membrane="POPC")
    _, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", 2 * ntwr, "badrst"))
    r = run()
    assert r.returncode == 14, r.stdout + r.stderr
    assert "cannot be read" in r.stderr
    assert not run.rep("eq2.rst").exists()
    assert not any("eq2.t02" in c for c in run.calls())


@pytest.mark.bash
def test_f536_a_restart_off_the_restart_writes_aborts(tmp_path):
    run = _Run(tmp_path, membrane="POPC")
    _, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", 2 * ntwr, "skew"))
    r = run()
    assert r.returncode == 14, r.stdout + r.stderr
    assert "not a restart write" in r.stderr
    assert not run.rep("eq2.rst").exists()


@pytest.mark.bash
def test_f536_a_blown_up_system_is_not_restarted(tmp_path):
    """IMPORTANT 2: "this error can also occur if the simulation has blown up"
    (pmemd.cuda, archive.ambermd.org/201612/0328.html)."""
    run = _Run(tmp_path, membrane="POPC")
    _, ntwr = _steps(run.out, "eq2")
    run.halt(("rep1/eq2.in", 2 * ntwr, "nan"))
    r = run()
    assert r.returncode == 16, r.stdout + r.stderr
    assert "BLEW UP" in r.stderr
    assert not any("eq2.t02" in c for c in run.calls())
    assert not run.rep("eq2.rst").exists()


@pytest.mark.bash
def test_f536_gives_up_after_box_restarts_with_exit_15(tmp_path):
    run = _Run(tmp_path, membrane="POPC")
    _, ntwr = _steps(run.out, "eq2")
    n = mdi.MEMBRANE_BOX_RESTARTS + 1
    run.halt(*[(f"rep1/eq2.{'in' if k == 1 else f't{k:02d}.in'}", ntwr - 1)
               for k in range(1, n + 1)])
    r = run()
    assert r.returncode == 15, r.stdout + r.stderr
    assert not run.rep("eq2.rst").exists()
    assert not run.rep("eq2.prov").exists()
    assert not any("eq3" in c for c in run.calls())


@pytest.mark.bash
def test_f536_a_failure_that_is_not_the_box_is_not_restarted(tmp_path):
    run = _Run(tmp_path, membrane="POPC")
    r = run(FAKE_FAIL="rep1/eq2.in")
    assert r.returncode == 3, r.stdout + r.stderr
    assert not any("eq2.t02" in c for c in run.calls())
    assert not run.rep("eq2.rst").exists()


@pytest.mark.bash
def test_f536_water_system_is_not_restarted(water):
    assert water.result.returncode != 0
    assert not any("eq2.t02" in c for c in water.calls())


@pytest.mark.bash
def test_f536_restart_inside_the_eq1_ramp_moves_the_temp0_window(tmp_path):
    """eq1 of a membrane carries the 100 -> T ramp (F521) in &wt, whose steps
    count from the start of each engine call: the stretch starts the window
    at 0 from the temperature the ramp has reached."""
    run = _Run(tmp_path, membrane="POPC", eq_ps=600.0)
    nstlim, ntwr = _steps(run.out, "eq1")
    eq1 = (run.out / "eq1.in").read_text(encoding="utf-8")
    m = re.search(r"istep1=0, istep2=(\d+), value1=100(?:\.0)?, "
                  r"value2=([0-9.]+)", eq1)
    ramp, temp = int(m.group(1)), float(m.group(2))
    assert ramp < nstlim and 2 * ntwr < ramp
    run.halt(("rep1/eq1.in", 2 * ntwr))
    _ok(run())
    t02 = run.rep("eq1.t02.in").read_text(encoding="utf-8")
    d = 2 * ntwr
    v = 100.0 + (temp - 100.0) * d / ramp
    assert (f"istep1=0, istep2={ramp - d}, value1={v:.4f}, "
            f"value2={m.group(2)}") in t02
    assert (f"istep1={ramp + 1 - d}, istep2={nstlim - d}, "
            f"value1={temp:.4f}") in t02
    assert "&wt type='END'" in t02
    assert f"nstlim={nstlim - d}" in t02


@pytest.mark.bash
def test_f536_a_wt_window_split_over_lines_is_not_moved(tmp_path):
    """MINOR 5: a &wt whose istep1 is not on its line cannot be moved: the
    stretch is not written (instead of replaying the window from step 0)."""
    run = _Run(tmp_path, membrane="POPC")
    _, ntwr = _steps(run.out, "eq2")
    p = run.out / "eq2.in"
    p.write_text(p.read_text(encoding="utf-8")
                 + " &wt type='TEMP0',\n  istep1=0, istep2=10, value1=300.0, "
                   "value2=300.0, &end\n", encoding="utf-8", newline="\n")
    run.halt(("rep1/eq2.in", ntwr + 1))
    r = run()
    assert r.returncode == 14, r.stdout + r.stderr
    assert "cannot be moved" in r.stderr


# --------------------------------------------------------------------------- #
# F545: -ref = the -c of each restrained stage (membrane only)                 #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_f545_membrane_ref_is_the_restart_of_the_previous_stage(memb):
    _ok(memb.result)
    calls = memb.calls()
    restrained = [c for c in calls if not re.search(r" -i \S*md\.in ", c)]
    # mini1-3, heat, eq1-3, stretch, eq4 (F566: the bilayer stage, ntr=0)
    assert len(restrained) == 3 + 1 + 3 + 1 + 1
    assert _flag(_call(calls, "rep1/eq4.in"), "-c") == "rep1/eq3.rst"
    for c in restrained:
        assert _flag(c, "-ref") == _flag(c, "-c"), c
    assert _flag(_call(calls, "rep1/heat.in"), "-ref") == "mini3.rst"
    assert _flag(_call(calls, "rep1/eq2.in"), "-ref") == "rep1/eq1.rst"
    # the restart stretch takes the partial restart of the stretch before
    assert (_flag(_call(calls, "rep1/eq2.t02.in"), "-ref")
            == "rep1/eq2.t01.rst.partial")
    assert _flag(_call(calls, "rep1/md.in"), "-ref") == ""


@pytest.mark.bash
def test_f545_water_system_keeps_the_initial_inpcrd_as_ref(water):
    for c in water.calls():
        assert _flag(c, "-ref") == "SYS.inpcrd", c


@pytest.mark.bash
def test_f545_a_stage_run_with_the_old_ref_is_redone(tmp_path):
    """MINOR 4: the records carry the -ref mode; a run made with -ref =
    inpcrd (REF_PREV=0, what every script before F545 did) is redone."""
    run = _Run(tmp_path, membrane="POPC", prod_ns=0.004, chunk_ns=0.002)
    script = run.out / "run_replicas.sh"
    text = script.read_text(encoding="utf-8")
    script.write_text(text.replace("\nREF_PREV=1 ", "\nREF_PREV=0 "),
                      encoding="utf-8", newline="\n")
    _ok(run())
    assert "ref prev" not in run.rep("heat.prov").read_text()
    _drop_production(run)
    script.write_text(text, encoding="utf-8", newline="\n")
    r = run()
    _ok(r)
    assert "minimisation redone" in r.stdout
    assert _flag(_call(run.calls(), "rep1/heat.in"), "-ref") == "mini3.rst"
    assert "ref prev" in run.rep("heat.prov").read_text()


# --------------------------------------------------------------------------- #
# F537: seeds of the stretches                                                 #
# --------------------------------------------------------------------------- #
def test_f537_restart_seeds_follow_the_rule_and_avoid_every_other_ig():
    reps, bases = ["rep1", "rep2"], [11111, 22222]
    stages = ["heat", "eq1", "eq2"]
    equil, _ = seed_rule.equil_seeds(reps, bases, stages, used=set(bases))
    rec, raised = seed_rule.restart_seeds(
        reps, bases, stages[1:], 3, used=set(bases) | seed_rule.recorded(equil))
    assert raised == 0
    assert rec["rep1"]["eq2"] == [11111 + seed_rule.EQUIL_OFFSET
                                  + seed_rule.RESTART_OFFSET * k + 2
                                  for k in (1, 2, 3)]
    allv = seed_rule.recorded_restarts(rec)
    assert len(allv) == 2 * 2 * 3
    assert not allv & seed_rule.recorded(equil)
    assert max(allv) < min(bases) + seed_rule.SEED_STRIDE


def test_f537_restart_seed_collisions_are_raised():
    rec, raised = seed_rule.restart_seeds(
        ["rep1"], [0], ["eq1"], 2,
        used={seed_rule.EQUIL_OFFSET + seed_rule.RESTART_OFFSET + 1})
    assert raised == 1
    assert rec["rep1"]["eq1"][0] == (seed_rule.EQUIL_OFFSET
                                     + seed_rule.RESTART_OFFSET + 2)


def test_f537_state_records_restart_seeds_and_production_avoids_them(tmp_path):
    ctx = _md_inputs(tmp_path, membrane="POPC", replicas=2)
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["box_restarts_max"] == mdi.MEMBRANE_BOX_RESTARTS
    assert extra["minimisation_cpu"] is True
    assert extra["restart_seed_rule"] == seed_rule.RESTART_RULE
    restarts = seed_rule.recorded_restarts(extra["restart_seeds"])
    # F566: 5 eq stages + the bilayer one (eq6)
    assert len(restarts) == 2 * 6 * mdi.MEMBRANE_BOX_RESTARTS
    assert not restarts & seed_rule.recorded(extra["chunk_seeds"])
    assert not restarts & seed_rule.recorded(extra["equil_seeds"])
    text = (tmp_path / "run_replicas.sh").read_text(encoding="utf-8")
    line = re.search(r"\nRESTART_SEEDS=\(([^)]*)\)", text).group(1).split()
    assert [int(v) for v in line] == [
        v for rep in ("rep1", "rep2") for st in ("eq1", "eq2", "eq3", "eq4",
                                                 "eq5", "eq6")
        for v in extra["restart_seeds"][rep][st]]


def test_f537_water_system_records_no_restart_seeds(tmp_path):
    extra = _md_inputs(tmp_path).state.data["stages"]["md-inputs"]["extra"]
    assert extra["box_restarts_max"] == 0
    assert extra["restart_seeds"] is None
    assert extra["minimisation_cpu"] is False
