"""F872: the stages that act on `--extra-ligand` asked for the set in four
places, each with its own copy of the preamble.

`ligprep`, `dock`, `placepose` and `assemble` all began the same way: import
`multilig`, read `ctx.paths`, call `wanted(ctx.args)`, and return doing
nothing when the answer was empty. That reading - "what the CONSOLE says the
set is" - now has one owner, `multilig.of_run(ctx)`, which is also what
`resnames_in_system` asks before falling back to `state.json`. The early
return stays at each site: what each returns when there is no set means
something different in each (built ligands, the set itself, the files
written, the lines and the serial), and merging those would be inventing a
shared meaning that is not there.

What these tests protect is the behaviour that must NOT change: a run without
`--extra-ligand` goes down exactly the route it always did, and a bad spec
still aborts in the stage that reads it, not later.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molechestra import multilig  # noqa: E402
from molechestra.errors import PreflightError  # noqa: E402

STAGES = {"s03_ligprep": "_build_extra_ligands",
          "s05_dock": "_extra_ligands",
          "s07_placepose": "_place_extra_ligands",
          "s08_assemble": "_write_extra_ligands"}

#: the rest of the arguments each takes, and what it returns with no set.
#: `assemble` hands the serial number back untouched, so its "nothing done"
#: is a tuple and not a list: that is why the early return is not shared.
NO_SET = {"s03_ligprep": ((42,), []),
          "s05_dock": ((None,), []),
          "s07_placepose": ((1,), []),
          "s08_assemble": (([], 7, 1), ([], 7))}


def _ctx(**kw):
    args = types.SimpleNamespace(extra_ligand=kw.pop("extra_ligand", None),
                                 resname=kw.pop("resname", "LIG"), **kw)
    return types.SimpleNamespace(args=args)


def test_f872_of_run_reads_the_console():
    # not 'ACE': that is the AMBER acetyl cap, and `wanted` rejects it (F324)
    ctx = _ctx(extra_ligand=["CCO:ETH", "CC(=O)O:AAC"])
    assert multilig.of_run(ctx) == [("CCO", "ETH"), ("CC(=O)O", "AAC")]


def test_f872_no_extra_ligand_is_an_empty_set():
    assert multilig.of_run(_ctx()) == []
    assert multilig.of_run(_ctx(extra_ligand=[])) == []


def test_f872_of_run_survives_a_ctx_without_args():
    """`wanted` is called with `getattr(ctx, 'args', None)`: `analyze` months
    later can reach it with a context the console never filled."""
    assert multilig.of_run(types.SimpleNamespace()) == []


def test_f872_of_run_still_validates():
    """It is `wanted`, so the checks it did are the checks it does: a reserved
    resname, a repeat and a collision with the main ligand all abort."""
    with pytest.raises(PreflightError):
        multilig.of_run(_ctx(extra_ligand=["CCO:WAT"]))
    with pytest.raises(PreflightError):
        multilig.of_run(_ctx(extra_ligand=["CCO:ETH", "CC:ETH"]))
    with pytest.raises(PreflightError):
        multilig.of_run(_ctx(extra_ligand=["CCO:LIG"], resname="LIG"))
    with pytest.raises(PreflightError):
        multilig.of_run(_ctx(extra_ligand=["CCO"]))      # no resname


def test_f872_resnames_in_system_reads_the_console_through_the_same_door():
    ctx = _ctx(extra_ligand=["CCO:ETH"])
    ctx.state = types.SimpleNamespace(data={})
    assert multilig.resnames_in_system(ctx) == ["ETH"]


@pytest.mark.parametrize("module,func", sorted(STAGES.items()))
def test_f872_each_stage_asks_through_of_run(module, func):
    src = (ROOT / "molechestra" / f"{module}.py").read_text(encoding="utf-8")
    body = src.split(f"def {func}(")[1].split("\ndef ")[0]
    assert "multilig.of_run(ctx)" in body, (
        f"{module}.{func} does not ask `multilig.of_run(ctx)` for the set")
    assert "multilig.wanted(" not in body, (
        f"{module}.{func} still calls `wanted` directly: the console side of "
        "the set has one reader, `multilig.of_run`")


@pytest.mark.parametrize("module,func", sorted(STAGES.items()))
def test_f872_each_stage_does_nothing_without_the_flag(module, func):
    """The single-ligand route: no set, nothing done, nothing read.

    The context deliberately has NO `paths`: a stage that looks at it before
    deciding there is nothing to do raises AttributeError here. The guard
    comes first, then the work."""
    import importlib
    stage = importlib.import_module(f"molechestra.{module}")
    ctx = _ctx()
    assert not hasattr(ctx, "paths")
    rest, expected = NO_SET[module]
    assert getattr(stage, func)(ctx, *rest) == expected
