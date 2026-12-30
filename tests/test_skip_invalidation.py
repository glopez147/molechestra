"""F187: --skip-existing did not propagate the invalidation to later stages.

`should_skip` only looked at each stage's own things (its outputs, its hash
and ITS flags). If a stage was redone (one of its flags changed, or its output
was missing), the stages consuming what it writes were skipped anyway because
their own outputs were still there: e.g. `all --skip-existing --ph 6`
re-protonated and redid the receptor, but 'dock' (without 'ph' in STAGE_ARGS)
was skipped and the poses of the pH 7.4 receptor stayed. The stages are
replaced by fakes that write their outputs and record themselves: AmberTools
is not needed.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from molechestra import STAGES, cli, pipeline
from molechestra.context import LIGAND_STAGES, no_ligand


def _ctx(tmp_path: Path, *argv: str, cmd: str = "all"):
    args = cli.build_parser().parse_args([cmd, "-o", str(tmp_path), *argv])
    return pipeline.make_ctx(args)


@pytest.fixture
def runs(monkeypatch):
    """Replaces the 11 stages with fakes; returns the list of those that ran
    (in order). Each run writes new content."""
    done: list[str] = []
    counter = {"n": 0}

    def fake(stage):
        def _f(ctx):
            done.append(stage)
            counter["n"] += 1
            if stage == "param" and no_ligand(ctx):
                ctx.state.record(stage, outputs=[])   # nothing to parameterise
                return
            outs = pipeline.primary_outputs(stage, ctx.paths)
            for o in outs:
                Path(o).parent.mkdir(parents=True, exist_ok=True)
                Path(o).write_text(f"{stage} run {counter['n']}\n")
            ctx.state.record(stage, outputs=outs)
        return _f

    for s in STAGES:
        monkeypatch.setitem(pipeline.STAGE_FUNCS, s, fake(s))
    monkeypatch.setattr(pipeline, "for_stage", lambda *a, **k: None)
    return done


def test_f187_redoing_a_stage_redoes_those_that_depend_on_it(
        tmp_path, runs, caplog):
    """The reported case: changing --ph redoes protonate and recprep (they have
    'ph'), and with that EVERYTHING that consumes the receptor; separate and
    ligprep do not depend on protonate and are still skipped."""
    pipeline.run_all(_ctx(tmp_path, "--smiles", "CCO"))
    assert runs == STAGES
    runs.clear()

    with caplog.at_level(logging.INFO, logger="molechestra"):
        pipeline.run_all(_ctx(tmp_path, "--smiles", "CCO", "--skip-existing",
                          "--ph", "6.0"))
    assert "separate" not in runs and "ligprep" not in runs
    for s in ("protonate", "recprep", "dock", "param", "placepose",
              "assemble", "tleap", "validate", "md-inputs"):
        assert s in runs, s
    # nothing silent: it says why 'dock' is re-run
    assert any("'dock'" in r.message and "'recprep'" in r.message
               for r in caplog.records), [r.message for r in caplog.records]


def test_f187_without_changes_everything_is_skipped(tmp_path, runs):
    pipeline.run_all(_ctx(tmp_path, "--smiles", "CCO"))
    runs.clear()
    pipeline.run_all(_ctx(tmp_path, "--smiles", "CCO", "--skip-existing"))
    assert runs == []


def test_f187_a_stage_redone_separately_invalidates_the_next_ones(tmp_path,
                                                                runs):
    """Also across invocations: a standalone 'molechestra dock' and then
    'all --skip-existing' must not skip placepose with the old pose."""
    pipeline.run_all(_ctx(tmp_path, "--smiles", "CCO"))
    runs.clear()
    ctx = _ctx(tmp_path, "--smiles", "CCO", "--exhaustiveness", "64",
               cmd="dock")
    pipeline.run_stage("dock", ctx)
    runs.clear()
    pipeline.run_all(_ctx(tmp_path, "--smiles", "CCO", "--exhaustiveness", "64",
                      "--skip-existing"))
    # param reads nothing from dock: the QM is not repeated for a docking change
    assert runs == ["placepose", "assemble", "tleap", "validate",
                        "md-inputs"]


def test_f187_new_ligprep_does_not_invalidate_the_receptor(tmp_path, runs):
    """What 'pool' does: a new substrate redoes ligprep, but the receptor copied
    from the protein (separate/protonate/recprep) does not depend on it."""
    pipeline.run_all(_ctx(tmp_path, "--smiles", "CCO"))
    runs.clear()
    pipeline.run_all(_ctx(tmp_path, "--smiles", "CCN", "--skip-existing"))
    assert runs == ["ligprep", "dock", "param", "placepose", "assemble",
                        "tleap", "validate", "md-inputs"]


def test_f187_without_ligand_empty_param_does_not_invalidate_what_follows(tmp_path,
                                                               runs):
    """F168: without a ligand and with nothing to parameterise, 'param' is always
    re-run (there is no output to check). That must not drag assemble, tleap...
    along on every re-entry: a stage without outputs feeds nobody."""
    pipeline.run_all(_ctx(tmp_path, "--no-ligand"))
    runs.clear()
    pipeline.run_all(_ctx(tmp_path, "--no-ligand", "--skip-existing"))
    assert runs == ["param"]


def test_f187_dependency_map_is_consistent():
    from molechestra.state import DEPENDS_ON
    assert set(DEPENDS_ON) == set(STAGES)
    for stage, deps in DEPENDS_ON.items():
        for d in deps:
            assert STAGES.index(d) < STAGES.index(stage), (stage, d)
    # ligand stages skipped without a ligand do not record: they do not invalidate
    assert set(LIGAND_STAGES) <= set(STAGES)
