"""F490: run_replicas.sh must not skip a heat/eq stage whose .rst belongs to
another topology or another protocol.

F473 made the orchestrator skip heat and every eq stage whose .rst already
exists, so relaunching with CLEAN=0 (--chunk-ns) does not burn GPU time again.
But "it exists" was the whole test: after re-parameterising the system (same
NATOM, other charges) or regenerating the .in files with another --temp or
other equilibration restraints, the production started from an eq*.rst of the
OLD system/protocol. The guard now records, next to each .rst, what it was run
from (prmtop, inpcrd, effective .in, input coordinates, DISANG file) and skips
the stage only if that record matches the current inputs exactly.

The tests run the real script with a fake engine.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_f470_continue import INPCRD, PRMTOP, _md_inputs


class _Run:
    def __init__(self, tmp_path: Path, **md_extra):
        md_extra.setdefault("prod_ns", 20.0)
        md_extra.setdefault("chunk_ns", 10.0)
        md_extra.setdefault("engine", "fake_md")
        self.tmp_path = tmp_path
        self.md_extra = md_extra
        self.out = _md_inputs(tmp_path, **md_extra).work
        self.system = tmp_path / "sys"
        self.system.mkdir()
        shutil.copy(PRMTOP, self.system / "SYS.prmtop")
        shutil.copy(INPCRD, self.system / "SYS.inpcrd")
        bindir = tmp_path / "bin"
        bindir.mkdir()
        self.counter = tmp_path / "calls.txt"
        fake = bindir / "fake_md"
        # every .rst it writes is different (call number + input .in), so a
        # stage that is redone changes the coordinates the next one reads
        fake.write_text(
            '#!/usr/bin/env bash\nset -e\nargs="$*"\n'
            f'echo "$args" >> "{self.counter.as_posix()}"\n'
            f'n=$(wc -l < "{self.counter.as_posix()}")\n'
            'while [ $# -gt 0 ]; do\n'
            '  case "$1" in -r) shift; echo "rst $n $RANDOM" > "$1";;\n'
            '  -o) shift; echo out > "$1";;\n'
            '  -x) shift; echo nc > "$1";; esac; shift\ndone\n',
            newline="\n")
        fake.chmod(0o755)
        self.env = dict(os.environ,
                        PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")

    def __call__(self):
        if self.counter.exists():
            self.counter.write_text("")
        return subprocess.run(["bash", str(self.out / "run_replicas.sh"),
                               str(self.system)], capture_output=True,
                              text=True, check=False, env=self.env)

    def calls(self) -> str:
        return self.counter.read_text() if self.counter.exists() else ""

    def drop_production(self):
        for p in self.system.glob("rep*/md.*"):
            p.unlink()


def _ok(r):
    assert r.returncode == 0, r.stdout + r.stderr


def _reparameterise(system: Path):
    """Same NATOM, other charges: here, simply other bytes in the prmtop."""
    with open(system / "SYS.prmtop", "a", newline="\n") as fh:
        fh.write("%COMMENT re-parameterised\n")
    for p in system.glob("mini*.rst"):
        p.unlink()


# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_f490_reparameterised_system_redoes_heat_and_eq(tmp_path):
    """Scenario A: re-parameterise, delete only mini*.rst, relaunch. With
    F473 heat/eq were skipped and production started from the old eq."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    _reparameterise(run.system)
    r = run()
    _ok(r)
    calls = run.calls()
    for rep in ("rep1", "rep2"):
        assert f"{rep}/heat.in" in calls
        assert f"{rep}/eq1.in" in calls
    assert "stale" in r.stdout


@pytest.mark.bash
def test_f490_regenerated_heat_protocol_redoes_heat_and_eq(tmp_path):
    """Scenario B: 'md-inputs --regen-inputs' with another --temp before any
    production chunk: the equilibration must follow the new protocol."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    _md_inputs(tmp_path, **dict(run.md_extra, temp=310.0))
    _ok(run())
    calls = run.calls()
    assert "rep1/heat.in" in calls
    assert "rep1/eq1.in" in calls


@pytest.mark.bash
def test_f490_a_changed_eq_stage_redoes_it_and_the_ones_after(tmp_path):
    """Only the stage whose .in changed and the ones that come after it
    (their input coordinates change) are redone; the earlier ones are kept."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    stages = sorted(p.stem for p in run.out.glob("eq*.in"))
    assert len(stages) >= 3
    third = run.out / f"{stages[2]}.in"
    third.write_text(third.read_text().replace("restraint", "restraint ",
                                               1) + "\n", newline="\n")
    _ok(run())
    calls = run.calls()
    assert "rep1/heat.in" not in calls
    assert f"rep1/{stages[0]}.in" not in calls
    assert f"rep1/{stages[1]}.in" not in calls
    for e in stages[2:]:
        assert f"rep1/{e}.in" in calls


@pytest.mark.bash
def test_f490_stale_equilibration_under_finished_chunks_aborts(tmp_path):
    """Redoing eq under chunks that already ran from the old one would mix two
    provenances: the next chunk continues from md.NNN.rst, not from the new
    eq. It must abort and say what to do, without running anything."""
    run = _Run(tmp_path)
    _ok(run())
    _reparameterise(run.system)
    r = run()
    assert r.returncode == 13, r.stdout + r.stderr
    assert "production" in r.stderr
    assert "rep1" in r.stderr
    calls = run.calls()
    assert "heat.in" not in calls
    assert "md.in" not in calls


@pytest.mark.bash
def test_f490_rewritten_mtimes_do_not_count_as_stale(tmp_path):
    """A copy with 'cp -a'/'tar -m', or the NTFS of the lab server (where utime does not
    work), leaves arbitrary mtimes: the guard compares contents, so an
    untouched directory is still resumed, even with every .rst OLDER than the
    prmtop and the .in files."""
    run = _Run(tmp_path)
    _ok(run())
    old = 1_000_000_000
    for p in run.system.rglob("*"):
        if p.is_file() and p.suffix != ".prmtop" and p.name != "mini3.rst":
            os.utime(p, (old, old))
    r = run()
    _ok(r)
    assert "heat.in" not in run.calls()
    assert "eq1.in" not in run.calls()


@pytest.mark.bash
def test_f490_a_heat_rst_without_record_is_redone_if_nothing_depends_on_it(
        tmp_path):
    """A heat.rst left by the F473 version has no record: its provenance is
    unknown. Without production on top it is redone (what every version
    before F473 did anyway)."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    for p in run.system.glob("rep*/*.prov"):
        p.unlink()
    _ok(run())
    assert "rep1/heat.in" in run.calls()


@pytest.mark.bash
def test_f490_a_heat_rst_without_record_under_chunks_aborts(tmp_path):
    run = _Run(tmp_path)
    _ok(run())
    for p in run.system.glob("rep*/*.prov"):
        p.unlink()
    r = run()
    assert r.returncode == 13, r.stdout + r.stderr
    assert "heat.in" not in run.calls()
    assert "ADOPT_PROVENANCE" in r.stderr


@pytest.mark.bash
def test_f490_adopt_provenance_writes_a_missing_record_and_resumes(tmp_path):
    """The way out for a directory run by the F473 version, with chunks on
    top: ADOPT_PROVENANCE=1 writes the missing records from the current
    inputs, loudly, and production resumes without redoing anything."""
    run = _Run(tmp_path)
    _ok(run())
    for p in run.system.glob("rep*/*.prov"):
        p.unlink()
    run.env["ADOPT_PROVENANCE"] = "1"
    r = run()
    _ok(r)
    assert "heat.in" not in run.calls()
    assert "eq1.in" not in run.calls()
    assert "ADOPT_PROVENANCE" in r.stderr
    assert (run.system / "rep1" / "heat.prov").is_file()
    del run.env["ADOPT_PROVENANCE"]
    _ok(run())                      # the adopted records now match
    assert "heat.in" not in run.calls()


@pytest.mark.bash
def test_f490_adopt_provenance_never_overrides_a_mismatched_record(tmp_path):
    run = _Run(tmp_path)
    _ok(run())
    _reparameterise(run.system)
    run.env["ADOPT_PROVENANCE"] = "1"
    r = run()
    assert r.returncode == 13, r.stdout + r.stderr
    assert "heat.in" not in run.calls()


@pytest.mark.bash
def test_f490_a_redo_cut_off_does_not_leave_the_old_rst_as_current(tmp_path):
    """A stale stage loses its old .rst and .prov BEFORE the engine runs: if
    the redo dies, the next launch must not find the old .rst next to a
    record and skip it."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    _reparameterise(run.system)
    fake = tmp_path / "bin" / "fake_md"
    good = fake.read_text()
    fake.write_text(good.replace(
        'args="$*"\n', 'args="$*"\ncase "$args" in *heat.in*) exit 1;; esac\n'),
        newline="\n")
    r = run()
    assert r.returncode != 0
    assert not (run.system / "rep1" / "heat.rst").exists()
    assert not (run.system / "rep1" / "heat.prov").exists()
    fake.write_text(good, newline="\n")
    _ok(run())
    assert "rep1/heat.in" in run.calls()


@pytest.mark.bash
def test_f490_new_topology_with_an_old_mtime_redoes_the_minimisation(
        tmp_path):
    """Review of F490: the minimisation was guarded by 'mini3.rst -ot
    $PRMTOP' only. A new prmtop/inpcrd that kept an old mtime (cp -a, tar,
    NTFS) left mini3.rst in place, heat was redone FROM the old minimised
    pose and its new .prov certified it. mini3.prov now records it."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    mini3 = (run.system / "mini3.rst").read_text()
    prm = run.system / "SYS.prmtop"
    with open(prm, "a", newline="\n") as fh:
        fh.write("%COMMENT other charges\n")
    old = 1_000_000_000
    os.utime(prm, (old, old))
    _ok(run())
    calls = run.calls()
    assert "mini1.in" in calls
    assert "rep1/heat.in" in calls
    assert (run.system / "mini3.rst").read_text() != mini3


@pytest.mark.bash
def test_f490_a_regenerated_mini_in_redoes_the_minimisation(tmp_path):
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    mini2 = run.out / "mini2.in"
    mini2.write_text(mini2.read_text() + "\n", newline="\n")
    _ok(run())
    assert "mini1.in" in run.calls()
    assert "rep1/heat.in" in run.calls()


@pytest.mark.bash
def test_f490_a_minimisation_cut_off_is_not_resumed(tmp_path):
    """mini1-3 write straight to mini*.rst (no .tmp): a mini3.rst cut halfway
    has no mini3.prov, so it is redone instead of resumed."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    (run.system / "mini3.prov").unlink()
    _ok(run())
    assert "mini1.in" in run.calls()


@pytest.mark.bash
def test_f490_adopt_never_takes_a_stage_after_one_just_redone(tmp_path):
    """Review of F490: legacy dir (no records), heat.rst missing but eq1.rst
    kept. With ADOPT_PROVENANCE=1 heat ran and eq1, which came from the OLD
    heat, was adopted as if it came from the new one."""
    run = _Run(tmp_path)
    _ok(run())
    run.drop_production()
    for p in run.system.glob("rep*/*.prov"):
        p.unlink()
    (run.system / "rep1" / "heat.rst").unlink()
    run.env["ADOPT_PROVENANCE"] = "1"
    _ok(run())
    calls = run.calls()
    assert "rep1/heat.in" in calls
    assert "rep1/eq1.in" in calls
    assert "rep2/heat.in" not in calls          # rep2 is adopted whole


RESTRAINT = "dist :2@CA :5@CB r1=0 r2=3.0 r3=3.5 r4=8 k={k}"


@pytest.mark.bash
def test_f490_a_changed_restraints_file_redoes_the_equilibration(tmp_path):
    """The DISANG file is an input of the stages that read it, and its content
    is not in the .in (only its name): if it changes they are redone."""
    run = _Run(tmp_path, restraint=[RESTRAINT.format(k=10)],
               restraint_stages="eq")
    _ok(run())
    run.drop_production()
    _md_inputs(tmp_path, **dict(run.md_extra,
                                restraint=[RESTRAINT.format(k=20)]))
    _ok(run())
    assert "rep1/eq1.in" in run.calls()


def test_f490_run_replicas_is_valid_bash(tmp_path):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    sh = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0).work \
        / "run_replicas.sh"
    r = subprocess.run([bash, "-n", "-"], input=sh.read_text(),
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
