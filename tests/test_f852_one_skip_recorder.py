"""F852: two copies of the same recorder for a stage that does not run.

`pipeline._skip_ligand_stage` (F165, bare protein) and `lig_in_str.skip_stage`
(F840, the pose comes in the input structure) did the same four things — log
it, drop the pending request, add the stage to the `meta` table of skipped
stages and never record it as done — with the reason as the only difference.
Two copies of a rule like "never as a completed stage" is one copy too many:
the next mode that skips a stage would have made a third.

There is one recorder now, `pipeline.mark_skipped(stage, ctx, reason)`, and
the reason is what the caller brings.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from molechestra import cli, lig_in_str, pipeline


def _ctx(tmp_path: Path, *argv: str, cmd: str = "all"):
    args = cli.build_parser().parse_args([cmd, "-o", str(tmp_path), *argv])
    return pipeline.make_ctx(args)


def test_f852_the_recorder_lives_in_pipeline_and_takes_the_reason():
    fn = getattr(pipeline, "mark_skipped", None)
    assert callable(fn), "pipeline.mark_skipped does not exist"
    import inspect
    assert list(inspect.signature(fn).parameters) == ["stage", "ctx", "reason"]


def test_f852_there_is_no_second_copy():
    assert not hasattr(lig_in_str, "skip_stage"), \
        "lig_in_str still has its own copy of the recorder"
    assert not hasattr(pipeline, "_skip_ligand_stage"), \
        "pipeline still has the private copy"
    # the reason of each mode stays with the mode that owns it
    assert lig_in_str.SKIP_REASON
    assert pipeline.NO_LIGAND_REASON


@pytest.mark.parametrize("flags, stage, fragment", [
    (("--no-ligand",), "ligprep", "--no-ligand"),
    (("--no-ligand",), "dock", "--no-ligand"),
    (("--lig-in-str", "BEN"), "recprep", "--lig-in-str"),
    (("--lig-in-str", "BEN"), "dock", "--lig-in-str"),
])
def test_f852_both_modes_record_through_it(tmp_path, monkeypatch, flags,
                                           stage, fragment):
    """The point of unifying: whichever mode skips the stage, the record is
    written by the same function."""
    seen = []
    real = pipeline.mark_skipped

    def spy(stage_, ctx_, reason):
        seen.append((stage_, reason))
        return real(stage_, ctx_, reason)

    monkeypatch.setattr(pipeline, "mark_skipped", spy)
    monkeypatch.setitem(pipeline.STAGE_FUNCS, stage,
                        lambda c: pytest.fail(f"{stage} must not run"))
    monkeypatch.setattr(pipeline, "for_stage", lambda *a, **k: pytest.fail(
        "a skipped stage needs no preflight"))
    pipeline.run_stage(stage, _ctx(tmp_path, *flags))
    assert len(seen) == 1 and seen[0][0] == stage
    assert fragment in seen[0][1]


@pytest.mark.parametrize("flags, stage", [
    (("--no-ligand",), "ligprep"),
    (("--lig-in-str", "BEN"), "dock"),
])
def test_f852_what_it_records_is_unchanged(tmp_path, monkeypatch, caplog,
                                           flags, stage):
    """The behaviour the two copies had, kept: logged, in the skipped table,
    and NOT a completed stage ('methods' reads the completed ones and would
    say there was a docking)."""
    ctx = _ctx(tmp_path, *flags)
    monkeypatch.setitem(pipeline.STAGE_FUNCS, stage,
                        lambda c: pytest.fail(f"{stage} must not run"))
    monkeypatch.setattr(pipeline, "for_stage", lambda *a, **k: None)
    with caplog.at_level(logging.INFO, logger="molechestra"):
        pipeline.run_stage(stage, ctx)
    assert "skipped" in caplog.text and stage in caplog.text
    meta = json.loads((tmp_path / "state.json").read_text())["meta"]
    table = meta.get(pipeline.SKIPPED_STAGES_KEY) or {}
    assert stage in table and table[stage]
    assert stage not in ctx.state.data["stages"]
