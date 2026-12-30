"""F224: the input structure did not stay in the work dir.

`separate` recorded in `state.json` the PATH it was invoked with
(`stages.separate.args.structure`) but did not copy the file. In the P3 system
(3ZDN) it was recorded as `systems/3ZDN_A.cif`, relative to a directory that
no longer exists: the starting structure is unrecoverable and the publishable
deposit (`molechestra bundle`) is left without the pipeline input.

The fix: `separate` copies the `--structure` into the work dir under a
canonical name (`entrada.<ext>`, today `input.<ext>`) and records it as one
more output, with its hash.

Pure Python: `gemmi` is replaced by a copy (all that is needed from
`gemmi convert` for an input that is already PDB).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from molechestra import cli, pipeline

#: a real residue (VAL 179 of 7XG6): enough for 'separate' to write
#: protein_raw.pdb without touching HETATM, metals or cofactor
PDB = """\
ATOM   1400  N   VAL A 179     -14.834 -29.180 -27.473  1.00  8.88           N
ATOM   1401  CA  VAL A 179     -16.283 -29.438 -27.530  1.00  8.83           C
ATOM   1402  C   VAL A 179     -16.625 -30.049 -26.179  1.00 10.22           C
ATOM   1403  O   VAL A 179     -16.269 -31.200 -25.898  1.00 10.11           O
ATOM   1404  CB  VAL A 179     -16.594 -30.402 -28.631  1.00  8.75           C
END
"""


def _args(tmp_path: Path, structure: Path, *extra: str):
    return cli.build_parser().parse_args(
        ["separate", "-o", str(tmp_path), "--structure", str(structure),
         "--no-ligand", "--no-cofactor", *extra])


@pytest.fixture
def fake_gemmi(monkeypatch):
    """`gemmi convert INPUT OUTPUT` -> copy (the input is already PDB)."""
    from molechestra import s01_separate

    def _run(cmd, **kw):
        shutil.copyfile(cmd[-2], cmd[-1])
    monkeypatch.setattr(s01_separate, "run", _run)


def _run_separate(tmp_path: Path, structure: Path, *extra: str):
    from molechestra import s01_separate
    ctx = pipeline.make_ctx(_args(tmp_path, structure, *extra))
    s01_separate.separate(ctx)
    return ctx


def _input_structure(tmp_path: Path, filename: str = "3ZDN_A.pdb", text: str = PDB):
    """The starting structure, OUTSIDE the work dir (the real case)."""
    d = tmp_path / "systems"
    d.mkdir(exist_ok=True)
    f = d / filename
    f.write_text(text, encoding="utf-8")
    return f


# --------------------------------------------------------------------------- #
# The copy                                                                     #
# --------------------------------------------------------------------------- #
def test_f218_separate_leaves_the_structure_in_the_work_dir(tmp_path, fake_gemmi):
    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    ctx = _run_separate(work, src)

    copy = ctx.paths.input_structure_copy()
    assert copy is not None, "separate did not leave the input structure"
    assert copy.parent == work
    assert copy.read_bytes() == src.read_bytes()
    # the name is canonical (it cannot overwrite full.pdb or protein_raw.pdb)
    # and keeps the extension, which is what gemmi looks at
    assert copy.name == "input.pdb"


def test_f218_the_hash_of_the_copy_is_in_state_json(tmp_path, fake_gemmi):
    """One more output of the stage: with its hash, like the others
    (reproducibility invariant). And the original name is recorded."""
    from molechestra.state import _sha256

    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    _run_separate(work, src)

    state_data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    sep = state_data["stages"]["separate"]
    assert sep["outputs"]["input.pdb"] == _sha256(src)
    assert sep["extra"]["structure_copy"] == "input.pdb"
    assert sep["extra"]["structure_original"] == "3ZDN_A.pdb"


def test_f218_a_structure_already_in_the_work_dir_is_not_duplicated(
        tmp_path, fake_gemmi):
    """Re-entering with `--structure work/input.pdb` (what is recorded) must
    not copy the file onto itself."""
    work = tmp_path / "work"
    work.mkdir()
    src = work / "input.pdb"
    src.write_text(PDB, encoding="utf-8")
    ctx = _run_separate(work, src)
    assert ctx.paths.input_structure_copy() == src
    assert src.read_text(encoding="utf-8") == PDB


def test_f218_a_pdb_named_like_an_output_overwrites_nothing(tmp_path,
                                                          fake_gemmi):
    """`--structure full.pdb` (that is the name of the gemmi conversion) must
    not overwrite the stage's own output: that is why the name is canonical."""
    work = tmp_path / "work"
    src = _input_structure(tmp_path, filename="full.pdb")
    ctx = _run_separate(work, src)
    assert ctx.paths.input_structure_copy().name == "input.pdb"
    assert (work / "full.pdb").is_file()


# --------------------------------------------------------------------------- #
# --skip-existing: the hash has to give away a different structure            #
# --------------------------------------------------------------------------- #
def test_f218_skip_existing_skips_separate_if_the_structure_is_the_same(
        tmp_path, fake_gemmi):
    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    _run_separate(work, src)
    ctx = pipeline.make_ctx(_args(work, src, "--skip-existing"))
    assert pipeline.should_skip("separate", ctx) is True


def test_f218_skip_existing_does_not_skip_if_the_structure_changed(tmp_path,
                                                              fake_gemmi,
                                                              caplog):
    """Same path, different content: before, it was skipped and the system kept
    being built from what was left on disk by the previous run."""
    import logging

    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    _run_separate(work, src)
    src.write_text(PDB.replace("-14.834", "-14.934"), encoding="utf-8")
    ctx = pipeline.make_ctx(_args(work, src, "--skip-existing"))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        assert pipeline.should_skip("separate", ctx) is False
    assert any("input structure" in r.getMessage() for r in caplog.records), \
        [r.getMessage() for r in caplog.records]


def test_f218_without_a_recorded_copy_the_skip_works_as_before(tmp_path,
                                                            fake_gemmi):
    """A system built BEFORE F224 has no copy: nothing can be compared and
    --skip-existing has to keep skipping (if it were re-run, 'separate' would
    abort on a path that no longer exists)."""
    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    _run_separate(work, src)
    state_data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    sep = state_data["stages"]["separate"]
    sep["outputs"].pop("input.pdb")
    sep["extra"].pop("structure_copy")
    (work / "state.json").write_text(json.dumps(state_data), encoding="utf-8")
    (work / "input.pdb").unlink()
    ctx = pipeline.make_ctx(_args(work, src, "--skip-existing"))
    assert pipeline.should_skip("separate", ctx) is True


# --------------------------------------------------------------------------- #
# The publishable deposit                                                      #
# --------------------------------------------------------------------------- #
def test_f218_the_bundle_takes_the_starting_structure(tmp_path,
                                                          fake_gemmi, caplog):
    """The reason for the fix: the Zenodo package carries the pipeline input
    even though the original path no longer exists."""
    import logging

    from molechestra.bundle import bundle_cmd
    from test_assembly import _ctx as ctx_bundle
    from test_assembly import _system

    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    _run_separate(work, src)
    state_data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    _system(work)                      # the rest of the system already built
    new = json.loads((work / "state.json").read_text(encoding="utf-8"))
    new["stages"]["separate"] = state_data["stages"]["separate"]
    (work / "state.json").write_text(json.dumps(new), encoding="utf-8")
    shutil.rmtree(tmp_path / "systems")          # the original path is gone

    ctx = ctx_bundle(work, system_name="X")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        bundle_cmd(ctx)
    copy = work / "bundle_X" / "preparation" / "input.pdb"
    assert copy.is_file(), sorted(
        p.name for p in (work / "bundle_X").rglob("*"))
    assert copy.read_text(encoding="utf-8") == PDB
    # only the bundle warnings: separate also names the "input structure"
    # in an INFO, and with the logger at DEBUG (from another test) caplog picks it up
    assert not any(r.getMessage().startswith("bundle: ")
                   and "input structure" in r.getMessage()
                   for r in caplog.records)
    # and the deposit says THAT is the pipeline input, not one more
    # intermediate PDB (the *.pdb glob ones)
    contents = (work / "bundle_X" / "CONTENTS.md").read_text(
        encoding="utf-8")
    lines = [x for x in contents.splitlines() if "input.pdb" in x]
    assert lines and "input structure" in lines[0], lines
