"""F487: 'continue --prmtop --rst' into a work dir that is not empty.

A segment by path numbers its chunks from 001 (chunks_before = 0) and its
continue.sh skips every chunk whose .rst is already there. Pointed at a
folder that already holds a production, the second segment ran NOTHING
(every chunk "already done") and CONTINUE.json/state.json recorded the ns
anyway; on top of that it overwrote rep*/start.rst, and the prmtop of the
folder if it had the same name and another content. Reproduced by the
scientific review (2026-12-06) with the fake engine of test_f480.

Helpers: those of test_f470_continue.py and test_f480_continue_foreign.py.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from test_f470_continue import _ascii_rst, _coords, _ctx
from test_f480_continue_foreign import _fake_engine, _foreign_tree

from molechestra.errors import PreflightError


def _continue(ctx):
    from molechestra.continue_md import continue_cmd

    return continue_cmd(ctx)


def _first_segment(tmp_path) -> Path:
    _foreign_tree(tmp_path)
    return _continue(_ctx(Path("seg"), add_ns=20.0, prmtop="own/SYS.prmtop",
                          rst=["own/rep1/md.004.rst"], chunk_ns=10.0,
                          engine="fake_md"))


def _chunks_ran(tmp_path):
    """What two real chunks leave: valid restarts (the fake engine writes a
    one-word file, which restart.check would refuse)."""
    for k in (1, 2):
        _ascii_rst(tmp_path / "seg" / "rep1" / f"md.{k:03d}.rst",
                   _coords() + [0.1] * 150, time=4000.0 + 10000.0 * k)


@pytest.mark.bash
def test_f487_foreign_into_a_folder_that_already_ran_aborts(tmp_path,
                                                            monkeypatch):
    """The exact case of the review: segment 1 runs 001-002, then a second
    foreign continue into the same -o from seg/rep1/md.002.rst."""
    monkeypatch.chdir(tmp_path)
    _first_segment(tmp_path)
    env = _fake_engine(tmp_path, tmp_path / "calls.txt")
    r = subprocess.run(["bash", "seg/continue_001/continue.sh"],
                       cwd=str(tmp_path), capture_output=True, text=True,
                       check=False, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    _chunks_ran(tmp_path)
    start_before = (tmp_path / "seg" / "rep1" / "start.rst").read_bytes()

    with pytest.raises(PreflightError) as e:
        _continue(_ctx(Path("seg"), add_ns=20.0, prmtop="own/SYS.prmtop",
                       rst=["seg/rep1/md.002.rst"], chunk_ns=10.0,
                       engine="fake_md"))
    msg = str(e.value)
    assert "rep1/md.001.rst" in msg and "another" in msg.lower()
    # nothing written, nothing recorded, nothing overwritten
    assert not (tmp_path / "seg" / "continue_002").exists()
    assert (tmp_path / "seg" / "rep1" / "start.rst").read_bytes() == \
        start_before
    state = json.loads((tmp_path / "seg" / "state.json").read_text())
    assert len(state["meta"]["continuations"]) == 1


def test_f487_foreign_into_a_folder_with_a_production_of_its_own_aborts(
        tmp_path, monkeypatch):
    """An molechestra work dir with rep*/md.rst (a production without
    --chunk-ns) is not a place for a segment by path either."""
    _foreign_tree(tmp_path)
    (tmp_path / "work" / "rep1").mkdir(parents=True)
    _ascii_rst(tmp_path / "work" / "rep1" / "md.rst",
               _coords() + [0.1] * 150, time=50600.0)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PreflightError) as e:
        _continue(_ctx(Path("work"), add_ns=20.0, prmtop="own/SYS.prmtop",
                       rst=["own/rep1/md.004.rst"], chunk_ns=10.0))
    assert "rep1/md.rst" in str(e.value)
    assert not (tmp_path / "work" / "rep1" / "start.rst").exists()
    assert not (tmp_path / "work" / "SYS.prmtop").exists()


def test_f487_a_segment_written_and_not_run_is_not_doubled(tmp_path,
                                                           monkeypatch):
    """Two foreign segments into the same folder, neither run: the second
    would number from 001 too, and the record would add the ns of both."""
    monkeypatch.chdir(tmp_path)
    _first_segment(tmp_path)
    with pytest.raises(PreflightError) as e:
        _continue(_ctx(Path("seg"), add_ns=20.0, prmtop="own/SYS.prmtop",
                       rst=["own/rep1/md.004.rst"], chunk_ns=10.0))
    assert "continue_001" in str(e.value)
    assert not (tmp_path / "seg" / "continue_002").exists()


def test_f487_another_topology_with_the_same_name_is_not_overwritten(
        tmp_path, monkeypatch):
    _foreign_tree(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "SYS.prmtop").write_text("another topology\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PreflightError) as e:
        _continue(_ctx(Path("work"), add_ns=20.0, prmtop="own/SYS.prmtop",
                       rst=["own/rep1/md.004.rst"], chunk_ns=10.0))
    assert "sha256" in str(e.value)
    assert (work / "SYS.prmtop").read_text() == "another topology\n"


def test_f487_a_start_rst_with_another_content_is_not_overwritten(
        tmp_path, monkeypatch):
    _foreign_tree(tmp_path)
    (tmp_path / "work" / "rep1").mkdir(parents=True)
    other = tmp_path / "work" / "rep1" / "start.rst"
    _ascii_rst(other, _coords() + [0.2] * 150, time=1234.0)
    before = other.read_bytes()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PreflightError) as e:
        _continue(_ctx(Path("work"), add_ns=20.0, prmtop="own/SYS.prmtop",
                       rst=["own/rep1/md.004.rst"], chunk_ns=10.0))
    assert "start.rst" in str(e.value)
    assert other.read_bytes() == before


def test_f487_an_empty_or_new_folder_still_works(tmp_path, monkeypatch):
    """The guard does not get in the way of the normal case, nor of a
    folder that already has the SAME topology (e.g. a copy of it)."""
    _foreign_tree(tmp_path)
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "SYS.prmtop").write_bytes(
        (tmp_path / "own" / "SYS.prmtop").read_bytes())
    monkeypatch.chdir(tmp_path)
    seg = _continue(_ctx(Path("work"), add_ns=20.0, prmtop="own/SYS.prmtop",
                         rst=["own/rep1/md.004.rst"], chunk_ns=10.0))
    assert (seg / "continue.sh").is_file()


def test_f487_the_own_mode_message_says_into_another_folder(tmp_path):
    """The own-mode abort used to suggest '--prmtop and --rst' without
    saying that it goes into ANOTHER folder: that is the road to B1."""
    _foreign_tree(tmp_path)
    seg = tmp_path / "seg"
    (seg / "rep1").mkdir(parents=True)
    (seg / "SYS.prmtop").write_bytes(
        (tmp_path / "own" / "SYS.prmtop").read_bytes())
    _ascii_rst(seg / "rep1" / "md.001.rst", _coords() + [0.1] * 150,
               time=14000.0)
    with pytest.raises(PreflightError) as e:
        _continue(_ctx(seg, add_ns=20.0))
    assert "another folder" in str(e.value)
