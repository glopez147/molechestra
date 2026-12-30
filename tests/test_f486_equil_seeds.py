"""F486: heat and every eq stage get their own `ig`.

heat starts from mini3.rst and every eq stage from the restart of the one
before: each is a new engine call, and an Amber restart carries no state of
the random number generator. Before F486 they all read the seed of the
replica, the same sequential-restart pattern F485 fixed for production
(Sindhikara et al. 2009, doi 10.1021/ct800573m). The rule lives in
molechestra/seeds.py: heat keeps s_r, eq stage n gets s_r + EQUIL_OFFSET + n.

The scripts are run with the fake engine of test_f485_chunk_seeds, which
writes down the ig of every input it receives.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_f470_continue import INPCRD, PRMTOP, _ctx, _md_inputs
from test_f485_chunk_seeds import _calls, _engine, _production


def _equil(calls) -> dict[tuple[str, str], int]:
    """{(rep, stage): ig} of the heat/eq calls."""
    out = {}
    for _inp, rst, ig in calls:
        m = re.search(r"(rep\d+)/(heat|eq\d+)\.rst", rst)
        if m:
            out[(m.group(1), m.group(2))] = ig
    return out


def _extra(work: Path) -> dict:
    st = json.loads((work / "state.json").read_text())
    return st["stages"]["md-inputs"]["extra"]


def _flat(rec: dict) -> dict[tuple[str, str], int]:
    return {(rep, k): ig for rep, row in rec.items() for k, ig in row.items()}


def _system(tmp_path: Path) -> Path:
    system = tmp_path / "sys"
    system.mkdir()
    shutil.copy(PRMTOP, system / "SYS.prmtop")
    shutil.copy(INPCRD, system / "SYS.inpcrd")
    return system


def _run(out: Path, system: Path, env: dict, **extra_env):
    return subprocess.run(["bash", str(out / "run_replicas.sh"), str(system)],
                          capture_output=True, text=True, check=False,
                          env=dict(env, **extra_env))


# --------------------------------------------------------------------------- #
def test_f486_the_rule_gives_every_stage_its_own_ig():
    from molechestra import seeds

    stages = ["heat", "eq1", "eq2", "eq3"]
    rec, raised = seeds.equil_seeds(["rep1", "rep2"], [11111, 22222], stages,
                                    used={11111, 22222})
    off = seeds.EQUIL_OFFSET
    assert rec == {"rep1": {"heat": 11111, "eq1": 11111 + off + 1,
                            "eq2": 11111 + off + 2, "eq3": 11111 + off + 3},
                   "rep2": {"heat": 22222, "eq1": 22222 + off + 1,
                            "eq2": 22222 + off + 2, "eq3": 22222 + off + 3}}
    assert raised == 0
    # bases one apart: rep2's eq1 would land on rep1's eq2 -> raised
    rec, raised = seeds.equil_seeds(["rep1", "rep2"], [1, 2], stages,
                                    used={1, 2})
    flat = list(_flat(rec).values())
    assert len(set(flat)) == len(flat)
    assert raised > 0
    # a stage that already ran keeps its ig, even if it repeats
    rec, _ = seeds.equil_seeds(["rep1"], [5], stages, used={5},
                               fixed={"rep1": {"heat": 5, "eq1": 5}})
    assert rec["rep1"]["eq1"] == 5
    assert rec["rep1"]["eq2"] not in (5,)


@pytest.mark.bash
def test_f486_each_stage_runs_with_its_own_ig_and_it_is_the_recorded_one(
        tmp_path):
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    system = _system(tmp_path)
    env, log = _engine(tmp_path)
    r = _run(out, system, env)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = _calls(log)
    eq = _equil(calls)
    stages = ["heat"] + sorted((p.stem for p in out.glob("eq*.in")),
                               key=lambda x: int(x[2:]))
    assert set(eq) == {(f"rep{i}", s) for i in (1, 2) for s in stages}
    assert len(set(eq.values())) == len(eq), eq     # all different
    extra = _extra(out)
    assert _flat(extra["equil_seeds"]) == eq          # what ran = recorded
    assert extra["equil_seeds_kept"] == 0
    assert "s_r +" in extra["equil_seed_rule"]
    # heat keeps the seed of the replica
    assert eq[("rep1", "heat")] == extra["seeds"][0]
    # production never takes an ig of heat/eq
    assert not set(_production(calls).values()) & set(eq.values())

    # losing eq3 (with production moved away): it reruns with the same ig
    # (this fake engine writes the same .rst every time, so eq4/eq5 still
    # match their records and are kept)
    for p in system.glob("rep*/md.*"):
        p.unlink()
    for name in ("eq3.rst", "eq3.prov"):
        (system / "rep1" / name).unlink()
    log.write_text("")
    r = _run(out, system, env)
    assert r.returncode == 0, r.stdout + r.stderr
    again = _equil(_calls(log))
    assert set(again) == {("rep1", "eq3")}
    assert all(again[k] == eq[k] for k in again)


@pytest.mark.bash
def test_f486_relaunching_is_idempotent(tmp_path):
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    system = _system(tmp_path)
    env, log = _engine(tmp_path)
    assert _run(out, system, env).returncode == 0
    first = _extra(out)["equil_seeds"]
    eff = {p: p.read_text() for p in system.glob("rep*/*.in")}
    # same md-inputs again: the same table, and nothing reruns
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0, engine="fake_md")
    assert _extra(out)["equil_seeds"] == first
    log.write_text("")
    r = _run(out, system, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _calls(log) == []
    # the effective inputs still say the ig each stage ran with
    assert {p: p.read_text() for p in system.glob("rep*/*.in")} == eff


def test_f486_no_equilibration_ig_is_shared_with_production_or_gamd(tmp_path):
    """F493: the GaMD run of a replica is one more engine call from the last
    eq; it must not take any ig of heat/eq or of the production chunks."""
    out = _md_inputs(tmp_path, prod_ns=30.0, chunk_ns=10.0, gamd=True).work
    extra = _extra(out)
    eq = set(_flat(extra["equil_seeds"]).values())
    prod = set(_flat(extra["chunk_seeds"]).values())
    gamd = set(extra["gamd"]["seeds"].values())
    assert len(eq) == len(_flat(extra["equil_seeds"]))
    assert not eq & prod
    assert not eq & gamd
    assert not prod & gamd


def test_f486_continue_never_reuses_an_equilibration_ig(tmp_path):
    from molechestra.continue_md import _used_seeds

    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0)
    used = _used_seeds(_ctx(tmp_path))
    assert set(_flat(_extra(tmp_path)["equil_seeds"]).values()) <= used


# --------------------------------------------------------------------------- #
# A run made with main (before F490/F486): no .prov, every stage with s_r     #
# --------------------------------------------------------------------------- #
def _legacy_run(work: Path, seeds: list[int], stages: list[str],
                chunks: int = 1) -> None:
    """What main's run_replicas.sh leaves: mini3.rst, every heat/eq .rst with
    its effective input carrying the seed of the replica, finished chunks,
    and no .prov anywhere."""
    (work / "mini3.rst").write_text("rst\n")
    for i, s_r in enumerate(seeds, start=1):
        rep = work / f"rep{i}"
        rep.mkdir(exist_ok=True)
        for st in stages:
            (rep / f"{st}.rst").write_text("rst\n")
            (rep / f"{st}.in").write_text(
                f"legacy {st}\n &cntrl\n  ig={s_r},\n /\n")
        for k in range(1, chunks + 1):
            (rep / f"md.{k:03d}.rst").write_text("rst\n")


def _stages(work: Path) -> list[str]:
    return ["heat"] + sorted((p.stem for p in work.glob("eq*.in")),
                             key=lambda x: int(x[2:]))


@pytest.mark.bash
def test_f486_a_run_made_with_main_resumes_with_adopt_and_keeps_its_ig(
        tmp_path):
    """md-inputs regenerated in the work dir of a chunked run made with main:
    the stages under the chunks are never redone (F490), so they keep the ig
    they ran with (the replica seed), in the record and in the .prov that
    ADOPT_PROVENANCE=1 writes; relaunching afterwards runs nothing again."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    seeds = _extra(out)["seeds"]
    stages = _stages(out)
    _legacy_run(out, seeds, stages, chunks=1)
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0, engine="fake_md")
    extra = _extra(out)
    for i, rep in enumerate(("rep1", "rep2")):
        assert set(extra["equil_seeds"][rep].values()) == {seeds[i]}
    assert extra["equil_seeds_kept"] == 2 * (len(stages) - 1)

    env, log = _engine(tmp_path)
    r = _run(out, out, env)
    assert r.returncode == 13, r.stdout + r.stderr       # no record: F490
    assert "ADOPT_PROVENANCE" in r.stderr
    r = _run(out, out, env, ADOPT_PROVENANCE="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _equil(_calls(log)) == {}                     # nothing redone
    assert set(_production(_calls(log))) == {("rep1", "002"),
                                             ("rep2", "002")}
    log.write_text("")
    r = _run(out, out, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _calls(log) == []

    en = (_methods(tmp_path, "en"))
    assert ("Of the 12 heating and equilibration stages, 10 had already run "
            "and kept the seed they ran with") in en


@pytest.mark.bash
def test_f486_adopt_refuses_a_record_that_would_lie_about_the_ig(tmp_path):
    """The same legacy run, but md-inputs regenerated where it cannot see
    rep*/ (another folder): the table gives the eq stages new ig, and adopting
    would certify an ig the stage never ran with. It aborts (exit 13) saying
    how to get out, instead of writing a false record."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    seeds = _extra(out)["seeds"]
    system = _system(tmp_path)
    _legacy_run(system, seeds, _stages(out), chunks=1)
    env, log = _engine(tmp_path)
    r = _run(out, system, env, ADOPT_PROVENANCE="1")
    assert r.returncode == 13, r.stdout + r.stderr
    assert "cannot adopt" in r.stderr
    # it does not suggest the ADOPT_PROVENANCE=1 that was just refused
    assert "ADOPT_PROVENANCE=1 writes it" not in r.stderr
    assert "md-inputs" in r.stderr
    assert not log.exists() or _calls(log) == []
    assert not list(system.glob("rep*/eq1.prov"))


@pytest.mark.bash
def test_f486_without_chunks_a_legacy_stage_is_redone_with_the_new_rule(
        tmp_path):
    """No production on top (--no-clean, no chunks): the stages without a
    record are redone (F490), and then with their own ig, not the old one."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    seeds = _extra(out)["seeds"]
    _legacy_run(out, seeds, _stages(out), chunks=0)
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0, engine="fake_md")
    extra = _extra(out)
    assert extra["equil_seeds_kept"] == 0
    env, log = _engine(tmp_path)
    r = _run(out, out, env)
    assert r.returncode == 0, r.stdout + r.stderr
    eq = _equil(_calls(log))
    assert _flat(extra["equil_seeds"]) == eq
    assert len(set(eq.values())) == len(eq)


# --------------------------------------------------------------------------- #
# methods                                                                      #
# --------------------------------------------------------------------------- #
def _methods(tmp_path, lang):
    from molechestra import methods

    methods.methods_cmd(_ctx(tmp_path, lang=lang))
    return (tmp_path / f"METHODS.{lang}.md").read_text(encoding="utf-8")


def test_f486_methods_states_one_seed_per_stage(tmp_path):
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0)
    en = _methods(tmp_path, "en")
    es = _methods(tmp_path, "es")
    assert "with random seeds 11111, 22222 for heating," in en
    assert "Each of the 5 equilibration stages used its own seed" in en
    assert "for heating and equilibration" not in en
    assert "Cada una de las 5 etapas de equilibrado uso su propia semilla" in es


def test_f486_methods_keeps_saying_shared_for_old_records(tmp_path):
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0)
    st_path = tmp_path / "state.json"
    st = json.loads(st_path.read_text())
    for key in ("equil_seeds", "equil_seed_rule", "equil_seeds_raised",
                "equil_seeds_kept"):
        st["stages"]["md-inputs"]["extra"].pop(key, None)
    st_path.write_text(json.dumps(st))
    en = _methods(tmp_path, "en")
    assert "for heating and equilibration" in en
    assert "equilibration stages used its own seed" not in en


def test_f486_methods_counts_the_stages_kept_with_the_replica_seed(tmp_path):
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0)
    st_path = tmp_path / "state.json"
    st = json.loads(st_path.read_text())
    rec = st["stages"]["md-inputs"]["extra"]["equil_seeds"]
    rec["rep1"]["eq1"] = rec["rep1"]["heat"]           # kept as it ran
    st_path.write_text(json.dumps(st))
    en = _methods(tmp_path, "en")
    assert ("Of the 12 heating and equilibration stages, 2 had already run "
            "and kept the seed they ran with") in en
    assert "Each of the 5 equilibration stages" not in en


@pytest.mark.bash
def test_f486_methods_does_not_claim_the_rule_for_kept_stages_with_other_seeds(
        tmp_path):
    """Review of 2026-12-06: a run with chunks done, md-inputs regenerated
    with other --seeds. The stages under the chunks keep the ig they ran with
    (11111, 61112, ...); methods must not say 'seeds 777, 888 for heating' nor
    'each stage used s_r + 50000 + n'."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    env, _log = _engine(tmp_path)
    r = _run(out, out, env)
    assert r.returncode == 0, r.stdout + r.stderr
    ran = _extra(out)["equil_seeds"]
    _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0, engine="fake_md",
               seeds="777 888")
    extra = _extra(out)
    assert extra["equil_seeds"] == ran
    assert extra["equil_seeds_kept"] == 12
    en = _methods(tmp_path, "en")
    assert "777, 888 for heating" not in en
    assert "equilibration stages used its own seed" not in en
    assert "had already run and kept the seed they ran with" in en
    r = _run(out, out, env)
    assert r.returncode == 0, r.stdout + r.stderr       # nothing to redo


def test_f493_a_gamd_run_already_done_keeps_its_ig_and_production_avoids_it(
        tmp_path):
    """Review of 2026-12-06: regenerating with more chunks over a GaMD run
    already done gave chunk 004 the ig GaMD ran with, and rewrote gamd.seeds."""
    out = _md_inputs(tmp_path, prod_ns=30.0, chunk_ns=10.0, gamd=True).work
    gamd = dict(_extra(out)["gamd"]["seeds"])
    for i in (1, 2):
        rep = out / f"rep{i}"
        rep.mkdir()
        (rep / "gamd.log").write_text("x\n")
        for k in (1, 2, 3):
            (rep / f"md.{k:03d}.rst").write_text("rst\n")
    _md_inputs(tmp_path, prod_ns=50.0, chunk_ns=10.0, gamd=True)
    extra = _extra(out)
    assert extra["gamd"]["seeds"] == gamd
    prod = set(_flat(extra["chunk_seeds"]).values())
    assert not prod & set(gamd.values())
