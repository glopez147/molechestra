"""F232: `--protein` and `--protein-h` did not stay in the work dir.

The same defect as F219 (`--ref-pdb`, `--cofactor-map`, `--config`), in the two
alternative entries for the protein:

* **`--protein`** (`protonate`): the raw protein that goes into pdb2pqr
  instead of `protein_raw.pdb` of 'separate'.
* **`--protein-h`** (`recprep`): the protonated protein the docking receptor
  is built from, instead of `protein_amber_H.pdb` of 'protonate'.

Both were read from their path, not copied to the work dir and not in
`STAGE_ARGS`: changing them did not re-run the stage under `--skip-existing`
and not even the path was left in `state.json`. The fix is F219's: a copy with
a canonical name (`protein_input.<ext>`, `protein_h_input.<ext>`) plus its
`.origin`, the flags in `STAGE_ARGS` and in `inputs.BY_FLAG` (inherited as the
copy, compared by content against the hash the stage recorded).
"""
from __future__ import annotations

import pytest

from molechestra import inputs, pipeline, state

PDB = ("ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00"
       "           N\n"
       "ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00  0.00"
       "           H\n"
       "END\n")


class _Done(Exception):
    """Interrupts the stage as soon as it has resolved its input."""


def _interrupt(*a, **k):
    raise _Done


# --------------------------------------------------------------------------- #
# The stages copy the protein and work against the copy                       #
# --------------------------------------------------------------------------- #
def _run_protonate(tmp_path, monkeypatch, protein):
    from molechestra import cli, pipeline, s02_protonate

    args = cli.build_parser().parse_args(
        ["protonate", "-o", str(tmp_path / "sis"), "--protein", str(protein)])
    ctx = pipeline.make_ctx(args)
    seen = {}

    def spy(protein_in, *a, **k):
        seen["protein_in"] = protein_in
        raise _Done

    # the first thing protonate does with the protein after resolving it
    monkeypatch.setattr(s02_protonate, "_split_caps", spy)
    with pytest.raises(_Done):
        s02_protonate.protonate(ctx)
    return ctx, seen["protein_in"]


def test_f232_la_proteina_pasada_por_ruta_queda_en_el_work_dir(
        tmp_path, monkeypatch):
    """The name ANALISIS.md reserved: 'protonate' with --protein copies it to
    the work dir, keeps the name it came with, and runs pdb2pqr against the
    COPY (the file that can be audited afterwards)."""
    protein = tmp_path / "fuera" / "mi_proteina.pdb"
    protein.parent.mkdir()
    protein.write_text(PDB)

    ctx, used = _run_protonate(tmp_path, monkeypatch, protein)

    copy = ctx.paths.work / "protein_input.pdb"
    assert copy.is_file()
    assert copy.read_bytes() == protein.read_bytes()
    assert used.resolve() == copy.resolve()
    assert inputs.original_name(ctx.paths.work, "protein_input") \
        == "mi_proteina.pdb"


def test_f232_protein_h_passed_by_path_stays_in_the_work_dir(
        tmp_path, monkeypatch):
    from molechestra import cli, s04_recprep

    protein_h = tmp_path / "fuera" / "receptor_H.pdb"
    protein_h.parent.mkdir()
    protein_h.write_text(PDB)
    args = cli.build_parser().parse_args(
        ["recprep", "-o", str(tmp_path / "sis"),
         "--protein-h", str(protein_h)])
    ctx = pipeline.make_ctx(args)

    def edit_the_original(ctx_):
        # once the stage has resolved its input, the file outside changes:
        # the receptor must come out of the COPY, not of the outside path
        protein_h.write_text(PDB.replace("ALA", "GLY"))
        return False                                   # apo: no cofactor

    monkeypatch.setattr(s04_recprep, "has_cofactor", edit_the_original)
    monkeypatch.setattr(s04_recprep, "_metals_for_docking", lambda c: [])
    monkeypatch.setattr(s04_recprep, "_receptor_pdbqt", _interrupt)
    with pytest.raises(_Done):
        s04_recprep.recprep(ctx)

    copy = ctx.paths.work / "protein_h_input.pdb"
    assert copy.is_file()
    assert copy.read_text() == PDB
    combined = ctx.paths.receptor_combined.read_text()
    assert "ALA" in combined and "GLY" not in combined
    assert inputs.original_name(ctx.paths.work, "protein_h_input") \
        == "receptor_H.pdb"


def test_f232_without_the_flag_nothing_is_copied(tmp_path, monkeypatch):
    """Without --protein the input already is protein_raw.pdb of the work dir:
    there is nothing to persist and no stray copy may appear."""
    from molechestra import cli, s02_protonate

    args = cli.build_parser().parse_args(
        ["protonate", "-o", str(tmp_path / "sis")])
    ctx = pipeline.make_ctx(args)
    ctx.paths.protein_raw.write_text(PDB)
    monkeypatch.setattr(s02_protonate, "_split_caps", _interrupt)
    with pytest.raises(_Done):
        s02_protonate.protonate(ctx)
    assert inputs.stored_copy(ctx.paths.work, "protein_input") is None


# --------------------------------------------------------------------------- #
# STAGE_ARGS and BY_FLAG                                                       #
# --------------------------------------------------------------------------- #
def test_f232_protein_flags_are_in_stage_args_and_by_flag():
    """Without STAGE_ARGS not even the path is kept and changing the flag does
    NOT re-run the stage; without BY_FLAG the relative path is inherited as
    typed (the F230 pattern) and compared by text."""
    assert "protein" in state.STAGE_ARGS["protonate"]
    assert "protein_h" in state.STAGE_ARGS["recprep"]
    assert inputs.BY_FLAG["protein"] == inputs.PROTEIN_STEM
    assert inputs.BY_FLAG["protein_h"] == inputs.PROTEIN_H_STEM


# --------------------------------------------------------------------------- #
# Re-entry and --skip-existing (F7, F46, F73)                                 #
# --------------------------------------------------------------------------- #
_CASES = (("protonate", "protein", "protein_input"),
          ("recprep", "protein_h", "protein_h_input"))


def _system_with(tmp_path, monkeypatch, stage, flag, stem):
    """`stage` run with a RELATIVE --<flag> from dirA; the copy and the record
    as the stage leaves them (record(inputs=[copy]))."""
    from molechestra import cli

    work = tmp_path / "sis"
    work.mkdir()
    dir_a = tmp_path / "dirA"
    dir_a.mkdir()
    (dir_a / "prot.pdb").write_text("ORIGINAL\n")
    monkeypatch.chdir(dir_a)
    args = cli.build_parser().parse_args(
        [stage, "-o", str(work), f"--{flag.replace('_', '-')}", "prot.pdb"])
    copied = inputs.persist(work, dir_a / "prot.pdb", stem, stage=stage,
                            what="x")
    st = state.State(work)
    st.data["stages"][stage] = {"status": "done",
                                "args": state.stage_args(stage, args),
                                "inputs": {copied.name: state._sha256(copied)}}
    st.save()
    return work, dir_a


@pytest.mark.parametrize("stage,flag,stem", _CASES)
def test_f232_same_path_with_other_content_reruns_the_stage(
        tmp_path, monkeypatch, stage, flag, stem):
    """The core of F232: the same path, edited by hand, did not re-run the
    stage under --skip-existing."""
    from molechestra import cli

    work, dir_a = _system_with(tmp_path, monkeypatch, stage, flag, stem)
    (dir_a / "prot.pdb").write_text("EDITADO A MANO\n")
    args = cli.build_parser().parse_args(
        [stage, "-o", str(work), f"--{flag.replace('_', '-')}", "prot.pdb"])
    unchanged, reason = state.State(work).args_unchanged(stage, args)
    assert not unchanged and flag in reason


@pytest.mark.parametrize("stage,flag,stem", _CASES)
def test_f232_relative_vs_absolute_of_same_file_does_not_rerun(
        tmp_path, monkeypatch, stage, flag, stem):
    from molechestra import cli

    work, dir_a = _system_with(tmp_path, monkeypatch, stage, flag, stem)
    args = cli.build_parser().parse_args(
        [stage, "-o", str(work), f"--{flag.replace('_', '-')}",
         str(dir_a / "prot.pdb")])
    assert state.State(work).args_unchanged(stage, args) == (True, "")


@pytest.mark.parametrize("stage,flag,stem", _CASES)
def test_f232_reentering_from_another_directory_inherits_the_copy(
        tmp_path, monkeypatch, stage, flag, stem):
    """Re-entering without the flag from another directory must not resolve
    'prot.pdb' against ANOTHER file of the same name (F230 pattern)."""
    from molechestra import cli

    work, _ = _system_with(tmp_path, monkeypatch, stage, flag, stem)
    dir_b = tmp_path / "dirB"
    dir_b.mkdir()
    (dir_b / "prot.pdb").write_text("OTRO ARCHIVO\n")
    monkeypatch.chdir(dir_b)
    args = cli.build_parser().parse_args([stage, "-o", str(work)])
    ctx = pipeline.make_ctx(args)
    pipeline.inherit_args(ctx, [stage], who=stage)
    assert open(getattr(args, flag)).read() == "ORIGINAL\n"
    assert ctx.state.args_unchanged(stage, args)[0]


@pytest.mark.parametrize("stage,flag,stem", _CASES)
def test_f232_inherited_protein_warns_that_it_replaces_the_stage_output(
        tmp_path, monkeypatch, caplog, stage, flag, stem):
    """Scientific review: once inherited, the copy replaces the output of the
    previous stage on every re-entry; redoing 'separate' with another
    structure would re-run 'protonate' on the OLD protein. That has to be a
    WARNING, not one more INFO among the inherited arguments."""
    import logging

    from molechestra import cli

    work, _ = _system_with(tmp_path, monkeypatch, stage, flag, stem)
    args = cli.build_parser().parse_args([stage, "-o", str(work)])
    ctx = pipeline.make_ctx(args)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        pipeline.inherit_args(ctx, [stage], who=stage)
    warned = [r.getMessage() for r in caplog.records
              if r.levelno == logging.WARNING]
    assert any(f"{stem}.pdb" in m and "prot.pdb" in m for m in warned), warned


@pytest.mark.parametrize("stage,flag,stem", _CASES)
def test_f232_flag_that_appears_reruns_the_stage(
        tmp_path, monkeypatch, stage, flag, stem):
    """A stage recorded WITHOUT the flag (or by a molechestra older than F232, which
    did not store the key) re-runs when the flag appears."""
    from molechestra import cli

    work, dir_a = _system_with(tmp_path, monkeypatch, stage, flag, stem)
    st = state.State(work)
    del st.data["stages"][stage]["args"][flag]          # pre-F232 state
    st.save()
    args = cli.build_parser().parse_args(
        [stage, "-o", str(work), f"--{flag.replace('_', '-')}", "prot.pdb"])
    unchanged, reason = state.State(work).args_unchanged(stage, args)
    assert not unchanged and flag in reason


# --------------------------------------------------------------------------- #
# The deposit                                                                  #
# --------------------------------------------------------------------------- #
def test_f232_bundle_describes_the_persisted_protein(tmp_path):
    """They already fell into "*.pdb", but described as an intermediate
    structure: they are an INPUT of the run."""
    from molechestra import bundle

    patterns = [pat for pat, _, _ in bundle.CONTENTS]
    for stem in ("protein_input", "protein_h_input"):
        pat = f"{stem}.*"
        assert pat in patterns, pat
        assert patterns.index(pat) < patterns.index("*.pdb")
