"""F485: one `ig` per production CHUNK, not per segment.

Found by the scientific review and confirmed with pmemd.cuda on the GPU
station (RTX 5080): the chunks 3 and 4 of one segment both ran with
ig=111111. `continue.sh` wrote ONE md.cont<SEG>.in per replica and used it
for every chunk of the segment, and
`run_replicas.sh` did the same with --chunk-ns. Every chunk is an engine call
from a restart, and an Amber restart carries no state of the random number
generator: two chunks with the same ig replay the same stream of Langevin
forces (Sindhikara et al. 2009, doi 10.1021/ct800573m).

The scripts are run here with a fake engine that writes down the ig of every
input it receives.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from test_f470_continue import (INPCRD, PRMTOP, _continue, _ctx,
                                _finished_chunks, _md_inputs)

FAKE = (
    '#!/usr/bin/env bash\nset -e\n'
    'while [ $# -gt 0 ]; do\n'
    '  case "$1" in\n'
    '    -i) shift; inp="$1";;\n'
    '    -r) shift; rst="$1"; echo rst > "$1";;\n'
    '    -o) shift; echo out > "$1";;\n'
    '    -x) shift; echo nc > "$1";;\n'
    '  esac; shift\n'
    'done\n'
    'ig=$(grep -o "ig=[0-9-]*" "$inp" | head -n1 | cut -d= -f2)\n'
    'echo "$inp $rst $ig" >> "__LOG__"\n')


def _engine(tmp_path: Path) -> tuple[dict, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "calls.txt"
    fake = bindir / "fake_md"
    fake.write_text(FAKE.replace("__LOG__", log.as_posix()), newline="\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return env, log


def _calls(log: Path) -> list[tuple[str, str, int]]:
    out = []
    for line in log.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:                 # the minimisations carry no ig
            out.append((parts[0], parts[1], int(parts[2])))
    return out


def _production(calls):
    """{(rep, chunk): ig} of the production calls (the .rst is md.NNN.rst*)."""
    out = {}
    for inp, rst, ig in calls:
        m = re.search(r"(rep\d+)/md\.(\d+)\.rst", rst)
        if m:
            out[(m.group(1), m.group(2))] = ig
        elif re.search(r"(rep\d+)/md\.rst", rst):
            out[(re.search(r"rep\d+", rst).group(0), "001")] = ig
    return out


def test_f485_the_rule_never_hands_out_an_ig_twice():
    from molechestra.seeds import chunk_seeds

    # bases 1 and 2: 1+2 == 2+1 collides inside the table, and 3 is taken
    table, raised = chunk_seeds([1, 2], [[1, 2], [1, 2]], used={1, 2, 3})
    flat = [x for row in table for x in row]
    assert len(set(flat)) == len(flat)
    assert not set(flat) & {1, 2, 3}
    assert raised > 0
    # the default seeds: the rule holds as written
    table, raised = chunk_seeds([11111, 22222], [[1, 2, 3], [1, 2, 3]],
                                used={11111, 22222})
    assert table == [[11112, 11113, 11114], [22223, 22224, 22225]]
    assert raised == 0


# --------------------------------------------------------------------------- #
# First batch: run_replicas.sh with --chunk-ns                                 #
# --------------------------------------------------------------------------- #
def _system(tmp_path):
    system = tmp_path / "sys"
    system.mkdir()
    shutil.copy(PRMTOP, system / "SYS.prmtop")
    shutil.copy(INPCRD, system / "SYS.inpcrd")
    return system


@pytest.mark.bash
def test_f485_each_chunk_of_the_first_batch_gets_its_own_ig(tmp_path):
    out = _md_inputs(tmp_path, prod_ns=30.0, chunk_ns=10.0,
                     engine="fake_md").work
    system = _system(tmp_path)
    env, log = _engine(tmp_path)

    def run():
        return subprocess.run(["bash", str(out / "run_replicas.sh"),
                               str(system)], capture_output=True, text=True,
                              check=False, env=env)

    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    calls = _calls(log)
    prod = _production(calls)
    assert len(prod) == 6                          # 2 replicas x 3 chunks
    assert len(set(prod.values())) == 6, prod      # all different
    # production never reuses the ig of heat/eq (also a restart chain)
    eq_igs = {ig for inp, rst, ig in calls
              if re.search(r"/(heat|eq\d+)\.rst", rst)}
    assert not eq_igs & set(prod.values())
    # and what ran is what is recorded
    st = json.loads((out / "state.json").read_text())
    extra = st["stages"]["md-inputs"]["extra"]
    rec = extra["chunk_seeds"]
    assert {(rep, k): ig for rep, row in rec.items()
            for k, ig in row.items()} == prod
    assert "s_r + k" in extra["chunk_seed_rule"]

    # relaunching after losing chunk 2 of rep1: the SAME ig again
    (system / "rep1" / "md.002.rst").unlink()
    log.write_text("")
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    again = _production(_calls(log))
    assert again == {("rep1", "002"): prod[("rep1", "002")]}


@pytest.mark.bash
def test_f485_without_chunks_production_does_not_reuse_the_eq_ig(tmp_path):
    out = _md_inputs(tmp_path, prod_ns=10.0, engine="fake_md").work
    system = _system(tmp_path)
    env, log = _engine(tmp_path)
    r = subprocess.run(["bash", str(out / "run_replicas.sh"), str(system)],
                       capture_output=True, text=True, check=False, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = _calls(log)
    prod = _production(calls)
    assert set(prod) == {("rep1", "001"), ("rep2", "001")}
    eq_igs = {ig for inp, rst, ig in calls
              if re.search(r"/(heat|eq\d+)\.rst", rst)}
    assert not eq_igs & set(prod.values())
    assert len(set(prod.values())) == 2


# --------------------------------------------------------------------------- #
# continue.sh                                                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_f485_each_chunk_of_a_continue_segment_gets_its_own_ig(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0, engine="fake_md")
    _finished_chunks(tmp_path, 10)
    seg = _continue(_ctx(tmp_path, add_ns=30.0, engine="fake_md"))
    env, log = _engine(tmp_path)

    def run():
        return subprocess.run(["bash", str(seg / "continue.sh")],
                              cwd=str(tmp_path), capture_output=True,
                              text=True, check=False, env=env)

    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    prod = _production(_calls(log))
    assert set(prod) == {(f"rep{i}", f"{k:03d}")
                         for i in (1, 2) for k in (11, 12, 13)}
    assert len(set(prod.values())) == 6, prod

    info = json.loads((seg / "CONTINUE.json").read_text())
    rec = info["chunk_seeds"]
    assert {(rep, k): ig for rep, row in rec.items()
            for k, ig in row.items()} == prod
    assert "s_r + k" in info["chunk_seed_rule"]
    # none of them was used by the first batch
    st = json.loads((tmp_path / "state.json").read_text())
    first = st["stages"]["md-inputs"]["extra"]
    old = set(first["seeds"]) | {ig for row in first["chunk_seeds"].values()
                                 for ig in row.values()}
    assert not old & set(prod.values())

    # relaunch with chunk 12 of rep2 lost: same ig, nothing else rerun
    (tmp_path / "rep2" / "md.012.rst").unlink()
    log.write_text("")
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert _production(_calls(log)) == {("rep2", "012"): prod[("rep2", "012")]}


def test_f485_a_second_segment_does_not_reuse_any_ig(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    s1 = _continue(_ctx(tmp_path, add_ns=20.0))
    _finished_chunks(tmp_path, 12)
    s2 = _continue(_ctx(tmp_path, add_ns=20.0))

    def igs(seg):
        rec = json.loads((seg / "CONTINUE.json").read_text())["chunk_seeds"]
        return [ig for row in rec.values() for ig in row.values()]

    a, b = igs(s1), igs(s2)
    assert len(set(a + b)) == len(a + b) == 8


def test_f485_the_scripts_no_longer_share_one_input_per_segment(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    seg = _continue(_ctx(tmp_path, add_ns=20.0))
    sh = (seg / "continue.sh").read_text()
    assert "md.cont$SEG.in" not in sh
    rr = (tmp_path / "run_replicas.sh").read_text()
    assert 'run_amber "$rep/md.in" "$rep/md.$tag.out"' not in rr


# --------------------------------------------------------------------------- #
# methods: what goes into a paper has to be true                               #
# --------------------------------------------------------------------------- #
def _methods(tmp_path, lang):
    from molechestra import methods

    ctx = _ctx(tmp_path)
    methods.methods_cmd(ctx)
    return (tmp_path / f"METHODS.{lang}.md").read_text(encoding="utf-8")


def test_f485_methods_states_the_rule_per_chunk(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    _continue(_ctx(tmp_path, add_ns=20.0))
    en = _methods(tmp_path, "en")
    assert "each production chunk" in en
    assert "s_r + k" in en


def test_f485_methods_does_not_claim_per_chunk_seeds_for_old_records(tmp_path):
    """A segment written before F485 has no chunk_seeds: its chunks shared the
    segment seed, and the text has to say so instead of the opposite."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    _continue(_ctx(tmp_path, add_ns=20.0))
    st_path = tmp_path / "state.json"
    st = json.loads(st_path.read_text())
    for h in st["meta"]["continuations"]:
        h.pop("chunk_seeds", None)
        h.pop("chunk_seed_rule", None)
    st["stages"]["md-inputs"]["extra"].pop("chunk_seeds", None)
    st_path.write_text(json.dumps(st))
    en = _methods(tmp_path, "en")
    assert "each production chunk" not in en
    assert "shared" in en


# --------------------------------------------------------------------------- #
# Second pass of the review                                                    #
# --------------------------------------------------------------------------- #
def test_f485_chunks_finished_by_an_older_script_are_recorded_as_they_ran(
        tmp_path):
    """Regenerating md-inputs over a chunked run started BEFORE F485: the
    chunks already done ran with the replica seed, and the record (and the
    methods text) has to say that, not s_r + k."""
    _md_inputs(tmp_path, prod_ns=30.0, chunk_ns=10.0)
    st_path = tmp_path / "state.json"
    st = json.loads(st_path.read_text())
    for key in ("chunk_seeds", "chunk_seed_rule", "chunk_seeds_raised",
                "chunk_seeds_reused"):
        st["stages"]["md-inputs"]["extra"].pop(key, None)
    st_path.write_text(json.dumps(st))
    _finished_chunks(tmp_path, 1)                 # chunk 001 done, old script

    _md_inputs(tmp_path, prod_ns=30.0, chunk_ns=10.0)
    extra = json.loads(st_path.read_text())["stages"]["md-inputs"]["extra"]
    rec = extra["chunk_seeds"]
    seeds = extra["seeds"]
    assert rec["rep1"]["001"] == seeds[0]
    assert rec["rep2"]["001"] == seeds[1]
    assert rec["rep1"]["002"] != seeds[0]
    assert extra["chunk_seeds_reused"] == 2
    en = _methods(tmp_path, "en")
    assert "2 chunks run earlier used the seed of their replica" in en


def test_f485_negative_seeds_are_refused(tmp_path):
    """ig=-1 is a seed from the clock (not reproducible) and pmemd seeds RANMAR
    with abs(ig): -n and n are the same stream."""
    from molechestra.errors import PreflightError

    with pytest.raises(PreflightError, match="negative"):
        _md_inputs(tmp_path, prod_ns=10.0, seeds="-1 5")
