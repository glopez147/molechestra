"""'molechestra continue' from a prmtop and a restart from elsewhere (F480-F482).

F480: the segment copied the prmtop into itself but `continue.sh` pointed at
      the path the user TYPED, relative to the folder they were in. The script
      runs from the segment, so it aborted ("own/SYS.prmtop is missing").
      Measured with pmemd.cuda on the GPU station (RTX 5080, 2026-12-06).
F481: the MANUAL says to analyse the old batch and the foreign segment together
      with --traj. Both are numbered from 001 and `_group` sorted the chunks of
      a replica by number only: a/001, seg/001, a/002, seg/002, with no error.
F482: a foreign prmtop with a bilayer and no --membrane got the isotropic
      barostat (ntp=1).

The helpers (fixture, hand-built restarts, Ctx) are those of
test_f470_continue.py.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_f470_continue import PRMTOP, _ascii_rst, _coords, _ctx

from molechestra.errors import PreflightError


def _foreign_tree(root: Path) -> None:
    """root/own/SYS.prmtop + root/own/rep1/md.004.rst, as on the GPU station."""
    own = root / "own"
    (own / "rep1").mkdir(parents=True)
    shutil.copy(PRMTOP, own / "SYS.prmtop")
    _ascii_rst(own / "rep1" / "md.004.rst", _coords() + [0.1] * 150,
               time=4000.0)


def _fake_engine(root: Path, log: Path) -> dict:
    bindir = root / "bin"
    bindir.mkdir()
    fake = bindir / "fake_md"
    fake.write_text(
        '#!/usr/bin/env bash\nset -e\n'
        f'echo "$*" >> "{log.as_posix()}"\n'
        'while [ $# -gt 0 ]; do\n'
        '  case "$1" in -p) shift; [ -f "$1" ] || exit 7;;\n'
        '  -r) shift; echo rst > "$1";; -o) shift; echo out > "$1";;\n'
        '  -x) shift; echo nc > "$1";; esac; shift\ndone\n', newline="\n")
    fake.chmod(0o755)
    return dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")


# --------------------------------------------------------------------------- #
# F480: the script has to use the copy inside the segment                      #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_f480_foreign_relative_prmtop_runs_from_another_cwd(tmp_path,
                                                            monkeypatch):
    """The exact case of the GPU station: `continue --prmtop own/SYS.prmtop --rst
    own/rep1/md.004.rst -o seg` from the parent folder, then the script."""
    _foreign_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    ctx = _ctx(Path("seg"), add_ns=20.0, prmtop="own/SYS.prmtop",
               rst=["own/rep1/md.004.rst"], chunk_ns=10.0, engine="fake_md")
    seg = _continue(ctx)

    sh = (seg / "continue.sh").read_text()
    assert 'PRMTOP="SYS.prmtop"' in sh
    assert "own/" not in sh.split("HERE=")[0].split('PRMTOP="')[1]

    log = tmp_path / "calls.txt"
    env = _fake_engine(tmp_path, log)
    r = subprocess.run(["bash", "seg/continue_001/continue.sh"],
                       cwd=str(tmp_path), capture_output=True, text=True,
                       check=False, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "seg" / "rep1" / "md.001.rst").exists()
    assert (tmp_path / "seg" / "rep1" / "md.002.rst").exists()
    assert "-p SYS.prmtop" in log.read_text()
    assert "topology: SYS.prmtop" in r.stdout


def test_f480_foreign_record_keeps_the_copy_and_the_absolute_source(
        tmp_path, monkeypatch):
    """CONTINUE.json names the topology the segment RUNS with (the copy) and
    where it came from, both absolute: a path relative to the folder the user
    happened to be in means nothing six months later."""
    _foreign_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    seg = _continue(_ctx(Path("seg"), add_ns=20.0, prmtop="own/SYS.prmtop",
                         rst=["own/rep1/md.004.rst"], chunk_ns=10.0))
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert Path(info["prmtop"]["path"]) == (tmp_path / "seg" /
                                            "SYS.prmtop").resolve()
    assert Path(info["prmtop"]["source"]) == (tmp_path / "own" /
                                              "SYS.prmtop").resolve()
    assert Path(info["replicas"][0]["source"]) == (
        tmp_path / "own" / "rep1" / "md.004.rst").resolve()


def test_f480_the_abort_message_names_the_topology_unambiguously(
        tmp_path, monkeypatch):
    _foreign_tree(tmp_path)
    _ascii_rst(tmp_path / "own" / "rep1" / "mini3.rst", _coords())
    monkeypatch.chdir(tmp_path)
    ctx = _ctx(Path("seg"), add_ns=20.0, prmtop="own/SYS.prmtop",
               rst=["own/rep1/mini3.rst"])
    with pytest.raises(PreflightError) as e:
        _continue(ctx)
    assert str((tmp_path / "own" / "SYS.prmtop").resolve()) in str(e.value)


def _continue(ctx):
    from molechestra.continue_md import continue_cmd

    return continue_cmd(ctx)


# --------------------------------------------------------------------------- #
# F481: old batch + foreign segment passed together with --traj                #
# --------------------------------------------------------------------------- #
def _nc(*parts) -> Path:
    return Path(*parts)


def test_f481_two_folders_keep_the_order_given_and_do_not_interleave():
    from molechestra.analysis.config import _group

    given = [_nc("a", "rep1", "md.001.nc"), _nc("a", "rep1", "md.002.nc"),
             _nc("seg", "rep1", "md.001.nc"), _nc("seg", "rep1", "md.002.nc")]
    out = _group(given)
    assert len(out) == 1
    assert out[0] == given


def test_f481_inside_each_folder_the_chunks_are_still_sorted():
    from molechestra.analysis.config import _group

    out = _group([_nc("a", "rep1", "md.002.nc"), _nc("a", "rep1", "md.nc"),
                  _nc("seg", "rep1", "md.002.nc"),
                  _nc("seg", "rep1", "md.001.nc"),
                  _nc("a", "rep1", "md.001.nc")])
    assert [p.parent.parent.name + "/" + p.name for p in out[0]] == [
        "a/md.nc", "a/md.001.nc", "a/md.002.nc",
        "seg/md.001.nc", "seg/md.002.nc"]


def test_f481_the_order_across_folders_is_said_out_loud(caplog):
    from molechestra.analysis.config import _group

    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _group([_nc("a", "rep1", "md.001.nc"), _nc("seg", "rep1", "md.001.nc")])
    assert any("rep1" in r.getMessage() and "order" in r.getMessage()
               for r in caplog.records)


def _segment_record(seg: Path, rep: str, source: Path) -> None:
    d = seg / "continue_001"
    d.mkdir(parents=True, exist_ok=True)
    (d / "CONTINUE.json").write_text(json.dumps({
        "mode": "foreign",
        "replicas": [{"rep": rep, "source": str(source.resolve())}]}))


def test_f481_a_segment_passed_BEFORE_the_batch_it_continues_aborts(tmp_path):
    """CONTINUE.json says what seg/rep1 started from: if that folder comes
    AFTER it on the command line the time axis would be reversed."""
    from molechestra.analysis.config import _group

    for f in ("a/rep1", "seg/rep1"):
        (tmp_path / f).mkdir(parents=True)
    _segment_record(tmp_path / "seg", "rep1",
                    tmp_path / "a" / "rep1" / "md.002.rst")
    with pytest.raises(PreflightError, match="continues"):
        _group([tmp_path / "seg/rep1/md.001.nc",
                tmp_path / "a/rep1/md.001.nc"])


def test_f481_a_segment_glued_to_ANOTHER_replica_aborts(tmp_path):
    """seg/rep1 was started from a/rep2 (the user passed that --rst first):
    joining folders by name would glue it to a/rep1."""
    from molechestra.analysis.config import _group

    for f in ("a/rep1", "a/rep2", "seg/rep1"):
        (tmp_path / f).mkdir(parents=True)
    _segment_record(tmp_path / "seg", "rep1",
                    tmp_path / "a" / "rep2" / "md.002.rst")
    with pytest.raises(PreflightError, match="rep2"):
        _group([tmp_path / "a/rep1/md.001.nc", tmp_path / "a/rep2/md.001.nc",
                tmp_path / "seg/rep1/md.001.nc"])


def test_f481_the_right_order_with_its_record_passes(tmp_path):
    from molechestra.analysis.config import _group

    for f in ("a/rep1", "seg/rep1"):
        (tmp_path / f).mkdir(parents=True)
    _segment_record(tmp_path / "seg", "rep1",
                    tmp_path / "a" / "rep1" / "md.002.rst")
    given = [tmp_path / "a/rep1/md.001.nc", tmp_path / "a/rep1/md.002.nc",
             tmp_path / "seg/rep1/md.001.nc"]
    assert _group(given) == [given]


def test_f481_a_segment_started_from_an_EARLIER_chunk_aborts(tmp_path):
    """Revision: seg started from a/rep1/md.004.rst and a/rep1 goes on to
    md.006.nc. 005 and 006 are another branch: glued in between, the time
    axis would jump back with the folders in the right order."""
    from molechestra.analysis.config import _group

    for f in ("a/rep1", "seg/rep1"):
        (tmp_path / f).mkdir(parents=True)
    _segment_record(tmp_path / "seg", "rep1",
                    tmp_path / "a" / "rep1" / "md.004.rst")
    old = [tmp_path / f"a/rep1/md.{k:03d}.nc" for k in range(1, 7)]
    with pytest.raises(PreflightError, match="md.004"):
        _group(old + [tmp_path / "seg/rep1/md.001.nc"])
    # up to the chunk it started from, it passes
    given = old[:4] + [tmp_path / "seg/rep1/md.001.nc"]
    assert _group(given) == [given]


def test_f481_one_folder_per_replica_is_unchanged():
    """The normal case (`rep*/` of one work dir) keeps sorting the replicas
    naturally, whatever the order they were found in."""
    from molechestra.analysis.config import _group

    out = _group([_nc("w", "rep10", "md.001.nc"), _nc("w", "rep2", "md.001.nc"),
                  _nc("w", "rep1", "md.002.nc"), _nc("w", "rep1", "md.001.nc")])
    assert [[p.parent.name + "/" + p.name for p in g] for g in out] == [
        ["rep1/md.001.nc", "rep1/md.002.nc"], ["rep2/md.001.nc"],
        ["rep10/md.001.nc"]]


# --------------------------------------------------------------------------- #
# F482: a bilayer continued without --membrane                                 #
# --------------------------------------------------------------------------- #
def _membrane_tree(root: Path,
                   labels: str = "ACE PC  PA  OL  ALA NME") -> None:
    """The fixture with residues renamed to a Lipid21 head and tails (a POPC
    is PC + PA + OL): only the RESIDUE_LABEL changes, the check of the
    restart does not look at it."""
    own = root / "own"
    (own / "rep1").mkdir(parents=True)
    text = PRMTOP.read_text()
    text = text.replace("ACE SER ALA GLY ALA NME", labels)
    (own / "MEM.prmtop").write_text(text, newline="\n")
    _ascii_rst(own / "rep1" / "md.004.rst", _coords() + [0.1] * 150,
               time=4000.0)


def test_f482_a_bilayer_without_membrane_aborts(tmp_path):
    _membrane_tree(tmp_path)
    ctx = _ctx(tmp_path / "seg", add_ns=20.0,
               prmtop=str(tmp_path / "own" / "MEM.prmtop"),
               rst=[str(tmp_path / "own" / "rep1" / "md.004.rst")],
               chunk_ns=10.0)
    with pytest.raises(PreflightError, match="--membrane"):
        _continue(ctx)
    assert not (tmp_path / "seg" / "continue_001").exists()


def test_f482_a_single_lipid21_code_only_warns(tmp_path, caplog):
    """Revision: PC is also phosphocholine (a ligand), SPM spermine, DHA a
    dehydroalanine. A Lipid21 phospholipid is always a head PLUS tails, so
    one single code is not a bilayer: it is said, and it does not abort."""
    _membrane_tree(tmp_path, labels="ACE PC  ALA GLY ALA NME")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        seg = _continue(_ctx(tmp_path / "seg", add_ns=20.0,
                             prmtop=str(tmp_path / "own" / "MEM.prmtop"),
                             rst=[str(tmp_path / "own" / "rep1" /
                                      "md.004.rst")],
                             chunk_ns=10.0))
    assert "ntp=1" in (seg / "md.in").read_text()
    assert any("PC" in r.getMessage() and "--membrane" in r.getMessage()
               for r in caplog.records)


def test_f482_a_bilayer_with_membrane_gets_ntp3(tmp_path):
    _membrane_tree(tmp_path)
    seg = _continue(_ctx(tmp_path / "seg", add_ns=20.0,
                         prmtop=str(tmp_path / "own" / "MEM.prmtop"),
                         rst=[str(tmp_path / "own" / "rep1" / "md.004.rst")],
                         chunk_ns=10.0, membrane="POPC"))
    md = (seg / "md.in").read_text()
    assert "ntp=3" in md


def test_f520_un_tramo_ajeno_de_bicapa_sale_con_el_protocolo_de_membrana(
        tmp_path):
    """Merge F520 + F480: the foreign md.in takes cut/taup/skinnb from s11."""
    from molechestra.s11_mdinputs import (MEMBRANE_CUT, MEMBRANE_SKINNB,
                                     MEMBRANE_TAUP, _num)
    _membrane_tree(tmp_path)
    seg = _continue(_ctx(tmp_path / "seg", add_ns=20.0,
                         prmtop=str(tmp_path / "own" / "MEM.prmtop"),
                         rst=[str(tmp_path / "own" / "rep1" / "md.004.rst")],
                         chunk_ns=10.0, membrane="POPC"))
    md = (seg / "md.in").read_text()
    assert f"cut={_num(MEMBRANE_CUT)}" in md
    assert f"skinnb={_num(MEMBRANE_SKINNB)}" in md
    assert f"taup={_num(MEMBRANE_TAUP)}" in md or "barostat=2" in md


def test_f482_membrane_on_a_system_without_lipids_warns(tmp_path, caplog):
    _foreign_tree(tmp_path)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        seg = _continue(_ctx(tmp_path / "seg", add_ns=20.0,
                             prmtop=str(tmp_path / "own" / "SYS.prmtop"),
                             rst=[str(tmp_path / "own" / "rep1" /
                                      "md.004.rst")],
                             chunk_ns=10.0, membrane="POPC"))
    assert "ntp=3" in (seg / "md.in").read_text()
    assert any("lipid" in r.getMessage() for r in caplog.records)


def test_f482_a_water_box_without_membrane_is_unchanged(tmp_path):
    _foreign_tree(tmp_path)
    seg = _continue(_ctx(tmp_path / "seg", add_ns=20.0,
                         prmtop=str(tmp_path / "own" / "SYS.prmtop"),
                         rst=[str(tmp_path / "own" / "rep1" / "md.004.rst")],
                         chunk_ns=10.0))
    assert "ntp=1" in (seg / "md.in").read_text()
