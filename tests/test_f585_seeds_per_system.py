"""F585: the ig tables of run_replicas.sh with several system folders.

md-inputs computes EQ_SEEDS (F486) and CHUNK_SEEDS (F485) looking at the
rep*/ of ITS work dir: stages and chunks that already ran there keep the ig
they ran with (often the replica seed, for runs made before F485/F486). The
orchestrator takes a LIST of system folders (`run --systems A B`). Before
F585 the same table went to every folder, so a folder that never ran got the
kept values too: every heat/eq stage of a replica with the replica seed, and
production chunk 1 with the ig of heat (Sindhikara et al. 2009, doi
10.1021/ct800573m: the same seed on sequential restarts).

Run with the fake engine of test_f485_chunk_seeds, which writes down the ig
of every input it receives.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
from test_f470_continue import _md_inputs
from test_f486_equil_seeds import _extra, _flat, _legacy_run, _stages, _system

#: the fake engine of test_f485_chunk_seeds, plus the folder it runs in (the
#: script cd's into each system folder, so -i/-r are relative paths)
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
    'echo "$(basename "$PWD") $inp $rst $ig" >> "__LOG__"\n')


def _engine(tmp_path: Path) -> tuple[dict, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "calls.txt"
    fake = bindir / "fake_md"
    fake.write_text(FAKE.replace("__LOG__", log.as_posix()), newline="\n")
    fake.chmod(0o755)
    return dict(os.environ,
                PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}"), log


def _calls_in(log: Path, folder: Path) -> dict[tuple[str, str], int]:
    """{(rep, stage-or-chunk): ig} of the engine calls run in `folder`."""
    out = {}
    if not log.exists():
        return out
    for line in log.read_text().splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[0] != folder.name:
            continue
        _cwd, _inp, rst, ig = parts
        m = re.search(r"(rep\d+)/(heat|eq\d+|md\.\d+|md)\.rst", rst)
        if m:
            out[(m.group(1), m.group(2))] = int(ig)
    return out


def _run(out: Path, systems: list[Path], env: dict, **extra_env):
    import subprocess

    return subprocess.run(
        ["bash", str(out / "run_replicas.sh"), *map(str, systems)],
        capture_output=True, text=True, check=False,
        env=dict(env, **extra_env))


@pytest.mark.bash
def test_f585_a_fresh_system_does_not_take_the_ig_kept_in_the_work_dir(
        tmp_path):
    """The work dir has a run made with main (every stage ig = s_r, one
    chunk done); md-inputs regenerated there keeps those ig (F486). A second
    system folder in the same `run --systems` never ran: it must get the
    per-stage rule, not the kept values."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    seeds = _extra(out)["seeds"]
    stages = _stages(out)
    _legacy_run(out, seeds, stages, chunks=1)
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0, engine="fake_md")
    extra = _extra(out)
    assert extra["equil_seeds_kept"] == 2 * (len(stages) - 1)

    fresh = _system(tmp_path)
    env, log = _engine(tmp_path)
    r = _run(out, [out, fresh], env, ADOPT_PROVENANCE="1")
    assert r.returncode == 0, r.stdout + r.stderr

    ran = {k: v for k, v in _calls_in(log, fresh).items()
           if k[1] == "heat" or k[1].startswith("eq")}
    assert set(ran) == {(f"rep{i}", s) for i in (1, 2) for s in stages}
    # every stage of the fresh folder with its own ig ...
    assert len(set(ran.values())) == len(ran), ran
    # ... and that ig is the rule, the one md-inputs would give a folder
    # that never ran (recorded as equil_seeds_fresh)
    assert _flat(extra["equil_seeds_fresh"]) == ran
    # the work dir itself kept what it ran with: nothing redone there
    assert not [k for k in _calls_in(log, out)
                if k[1] == "heat" or k[1].startswith("eq")]


@pytest.mark.bash
def test_f585_production_of_a_fresh_system_never_reuses_a_kept_chunk_ig(
        tmp_path):
    """Same set-up: chunk 001 of the work dir ran with the replica seed
    (before F485), so the record keeps it. The fresh folder runs its chunk 001
    with the rule (s_r + 1), never with the ig of its own heat."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    seeds = _extra(out)["seeds"]
    _legacy_run(out, seeds, _stages(out), chunks=1)
    # a record written before F485/F486: no per-chunk or per-stage table
    st = json.loads((out / "state.json").read_text())
    for key in ("chunk_seeds", "equil_seeds"):
        st["stages"]["md-inputs"]["extra"].pop(key, None)
    (out / "state.json").write_text(json.dumps(st))
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0, engine="fake_md")
    extra = _extra(out)
    assert extra["chunk_seeds_reused"] == 2
    assert extra["chunk_seeds"]["rep1"]["001"] == seeds[0]

    fresh = _system(tmp_path)
    env, log = _engine(tmp_path)
    r = _run(out, [out, fresh], env, ADOPT_PROVENANCE="1")
    assert r.returncode == 0, r.stdout + r.stderr
    ran = _calls_in(log, fresh)
    prod = {(rep, k[3:]): ig for (rep, k), ig in ran.items()
            if k.startswith("md.")}
    assert prod[("rep1", "001")] == seeds[0] + 1
    assert prod == _flat(extra["chunk_seeds_fresh"])
    eq_igs = {ig for (rep, k), ig in ran.items() if not k.startswith("md")}
    assert not set(prod.values()) & eq_igs
    # in the work dir only chunk 002 ran, with the recorded ig
    work = {(rep, k[3:]): ig for (rep, k), ig in _calls_in(log, out).items()
            if k.startswith("md.")}
    assert work == {(rep, "002"): extra["chunk_seeds"][rep]["002"]
                    for rep in ("rep1", "rep2")}


@pytest.mark.bash
def test_f585_without_kept_stages_both_tables_are_the_same(tmp_path):
    """Nothing ran in the work dir: the fresh table is the recorded one, and
    state.json does not carry a second copy of it."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    extra = _extra(out)
    assert "equil_seeds_fresh" not in extra
    assert "chunk_seeds_fresh" not in extra
    a, b = _system(tmp_path), tmp_path / "sys2"
    b.mkdir()
    for f in a.iterdir():
        (b / f.name).write_bytes(f.read_bytes())
    env, log = _engine(tmp_path)
    r = _run(out, [a, b], env)
    assert r.returncode == 0, r.stdout + r.stderr
    ra = _calls_in(log, a)
    assert ra == _calls_in(log, b)
    assert {k: v for k, v in ra.items() if not k[1].startswith("md")} \
        == _flat(extra["equil_seeds"])
