"""F219: inputs passed by PATH did not stay in the work dir.

Same defect as F224 (the input structure), in the rest of the inputs:

* **`--ref-pdb`** is the worst. It is the 3D geometry `param` computes the
  charges with: it changes the chemical result of the run. It was not copied to
  the work dir and **was not even in `STAGE_ARGS['param']`**, so not even its
  path stayed in `state.json`: `param` named it in the log and nothing else.
  With that, one cannot audit which geometry the charges came from, `param` is
  not re-run when it changes, and it does not go into the `bundle` deposit.
* **`--cofactor-map`**: the path stays (`STAGE_ARGS['assemble']`), the file
  does not.
* **`--config`**: only the values that fall into some `STAGE_ARGS` survive;
  the file is not copied and the deposit does not show which configuration the
  run used.

The fix is F224's: a copy with a canonical name inside the work dir, the
original name recorded in `state.json`, and `ref_pdb` added to
`STAGE_ARGS['param']`.
"""
from __future__ import annotations

import pytest

from molechestra import inputs, pipeline, state


# --------------------------------------------------------------------------- #
# The common helper                                                            #
# --------------------------------------------------------------------------- #
def test_input_is_copied_with_canonical_name_and_returns_the_copy(tmp_path):
    work = tmp_path / "sistema"
    work.mkdir()
    source = tmp_path / "afuera" / "mi_ligando.pdb"
    source.parent.mkdir()
    source.write_text("ATOM      1  C1  LIG A   1       0.000   0.000   0.000\n")

    copied = inputs.persist(work, source, "ref_param",
                              stage="param", what="reference geometry")

    assert copied.parent == work
    assert copied.name == "ref_param.pdb"          # canonical, not the original
    assert copied.read_bytes() == source.read_bytes()


def test_input_keeps_its_extension_because_it_decides_the_reader(tmp_path):
    """A .cif renamed .pdb is not read by gemmi: the extension is part of the data."""
    work = tmp_path / "s"
    work.mkdir()
    source = tmp_path / "x.cif"
    source.write_text("data_X\n")
    assert inputs.persist(work, source, "entrada_param",
                             stage="param", what="x").name == "entrada_param.cif"


def test_old_copy_with_another_extension_does_not_survive(tmp_path):
    """Otherwise the system ends up with TWO inputs and nobody knows which was used."""
    work = tmp_path / "s"
    work.mkdir()
    (work / "ref_param.cif").write_text("viejo")
    source = tmp_path / "nuevo.pdb"
    source.write_text("nuevo")

    inputs.persist(work, source, "ref_param", stage="param", what="x")

    assert not (work / "ref_param.cif").exists()
    assert (work / "ref_param.pdb").read_text() == "nuevo"


def test_running_against_its_own_copy_does_not_delete_it(tmp_path):
    """Re-running the stage with the path of the copy has to be idempotent."""
    work = tmp_path / "s"
    work.mkdir()
    source = tmp_path / "o.pdb"
    source.write_text("datos")
    copied = inputs.persist(work, source, "ref_param", stage="param", what="x")
    second = inputs.persist(work, copied, "ref_param", stage="param", what="x")
    assert second == copied
    assert copied.read_text() == "datos"


# --------------------------------------------------------------------------- #
# --ref-pdb: the one that changes the charges                                  #
# --------------------------------------------------------------------------- #
def test_f219_ref_pdb_is_in_param_stage_args():
    """Without this not even the path is kept, and changing --ref-pdb does NOT
    re-run 'param': the system keeps charges from another geometry without a
    warning."""
    assert "ref_pdb" in state.STAGE_ARGS["param"]


def test_f219_param_uses_the_copy_and_records_it(tmp_path, monkeypatch):
    """`param` has to compute the charges against the copy in the work dir,
    and record which file it came from."""
    from molechestra import cli, pipeline, s06_param

    ref = tmp_path / "fuera" / "lig_cristal.pdb"
    ref.parent.mkdir(parents=True)
    ref.write_text("ATOM      1  C1  LIG A   1       0.000   0.000   0.000\n")

    args = cli.build_parser().parse_args(
        ["param", "-o", str(tmp_path / "sis"), "--ref-pdb", str(ref),
         "--resname", "LIG", "--charge", "0"])
    ctx = pipeline.make_ctx(args)
    ctx.paths.work.mkdir(parents=True, exist_ok=True)

    seen = {}

    def interrupt(ctx_, *a, **k):
        # interrupts as soon as 'param' has resolved the reference geometry
        raise _Done

    class _Done(Exception):
        pass

    monkeypatch.setattr(s06_param, "_resolve_charge", interrupt)
    with pytest.raises(_Done):
        s06_param.param(ctx)
    seen["copied"] = ctx.paths.work / "ref_param.pdb"
    assert seen["copied"].is_file()
    assert seen["copied"].read_bytes() == ref.read_bytes()


def test_f219_original_ref_pdb_name_is_kept_in_the_state(tmp_path):
    """The copy always has the same name: the name it came with is the datum
    that allows tracing it back to its source."""
    work = tmp_path / "s"
    work.mkdir()
    source = tmp_path / "3ZDN_lig_cristal.pdb"
    source.write_text("x")
    inputs.persist(work, source, "ref_param", stage="param", what="x")
    # the helper does not write state.json: the stage does. What is required
    # here is that it returns the name it came with, so the stage records it.
    assert inputs.original_name(work, "ref_param") == "3ZDN_lig_cristal.pdb"


# --------------------------------------------------------------------------- #
# --cofactor-map y --config                                                    #
# --------------------------------------------------------------------------- #
def test_f219_cofactor_map_stays_in_the_work_dir(tmp_path, monkeypatch):
    from molechestra import s08_assemble

    mp = tmp_path / "mapa.txt"
    mp.write_text("C1 C1\nC2 C2\n")
    work = tmp_path / "s"
    work.mkdir()
    copied = inputs.persist(work, mp, "cofactor_map",
                              stage="assemble", what="atom map")
    assert copied.name == "cofactor_map.txt"
    assert s08_assemble._parse_map(copied) == s08_assemble._parse_map(mp)


def test_f219_config_stays_in_the_work_dir(tmp_path):
    cfg = tmp_path / "mi_corrida.yaml"
    cfg.write_text("ph: 7.4\n")
    work = tmp_path / "s"
    work.mkdir()
    copied = inputs.persist(work, cfg, "config", stage="all",
                              what="configuration file")
    assert copied.name == "config.yaml"
    assert copied.read_text() == "ph: 7.4\n"


def test_f219_ligand_reference_geometry_stays_in_the_work_dir(
        tmp_path, monkeypatch):
    """The name ANALISIS.md asked for: the regression of the case that changes
    the charges, end to end through the 'param' stage and not only through the
    helper."""
    test_f219_param_uses_the_copy_and_records_it(tmp_path, monkeypatch)
    assert inputs.original_name(tmp_path / "sis", "ref_param") \
        == "lig_cristal.pdb"


def test_f219_bundle_takes_the_persisted_inputs(tmp_path):
    """Persisting them is useless if the deposit does not carry them: config.*
    and cofactor_map.* were caught by no bundle pattern."""
    from test_assembly import _ctx, _system

    from molechestra.bundle import bundle_cmd

    _system(tmp_path)
    for stem, source, text in (("config", "mi.yaml", "ph: 7.4\n"),
                                ("cofactor_map", "mapa.txt", "C1 C1\n"),
                                ("ref_param", "lig_cristal.pdb", "END\n")):
        f = tmp_path / source
        f.write_text(text, encoding="utf-8")
        inputs.persist(tmp_path, f, stem, stage="t", what="t")
        f.unlink()
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    prep_dir = tmp_path / "bundle_X" / "preparation"
    for name in ("config.yaml", "cofactor_map.txt", "ref_param.pdb",
                   "config.origin", "cofactor_map.origin", "ref_param.origin"):
        assert (prep_dir / name).is_file(), name
    assert (prep_dir / "config.origin").read_text(encoding="utf-8").strip() \
        == "mi.yaml"


# --------------------------------------------------------------------------- #
# Scientific review of 2026-11-20: inheritance and comparison by path         #
# --------------------------------------------------------------------------- #
def _system_with_ref(tmp_path, monkeypatch):
    """'param' run with a RELATIVE --ref-pdb from dirA; the copy in the work
    dir, as the stage leaves it."""
    from molechestra import cli

    work = tmp_path / "sis"
    work.mkdir()
    dir_a = tmp_path / "dirA"
    dir_a.mkdir()
    (dir_a / "lig.pdb").write_text("ORIGINAL\n")
    monkeypatch.chdir(dir_a)
    args = cli.build_parser().parse_args(
        ["param", "-o", str(work), "--ref-pdb", "lig.pdb", "--resname", "LIG"])
    copied = inputs.persist(work, dir_a / "lig.pdb", inputs.REF_PARAM_STEM,
                              stage="param", what="x")
    st = state.State(work)
    # like record("param", inputs=[ref]): the copy with its hash
    st.data["stages"]["param"] = {"status": "done",
                                  "args": state.stage_args("param", args),
                                  "inputs": {copied.name: state._sha256(copied)}}
    st.save()
    return work, dir_a


def test_f219_reentering_from_another_directory_inherits_the_copy(
        tmp_path, monkeypatch):
    """BLOCKER from the review: the inherited relative path resolved against
    ANOTHER lig.pdb in the directory it was re-entered from (F230 pattern)."""
    from molechestra import cli

    work, _ = _system_with_ref(tmp_path, monkeypatch)
    dir_b = tmp_path / "dirB"
    dir_b.mkdir()
    (dir_b / "lig.pdb").write_text("OTRO ARCHIVO\n")
    monkeypatch.chdir(dir_b)
    args = cli.build_parser().parse_args(
        ["param", "-o", str(work), "--resname", "LIG"])
    ctx = pipeline.make_ctx(args)
    pipeline.inherit_args(ctx, ["param"], who="param")
    assert open(args.ref_pdb).read() == "ORIGINAL\n"
    assert ctx.state.args_unchanged("param", args)[0]


def test_f219_same_path_with_other_content_reruns_param(
        tmp_path, monkeypatch):
    from molechestra import cli

    work, dir_a = _system_with_ref(tmp_path, monkeypatch)
    (dir_a / "lig.pdb").write_text("EDITADO A MANO\n")
    args = cli.build_parser().parse_args(
        ["param", "-o", str(work), "--ref-pdb", "lig.pdb", "--resname", "LIG"])
    unchanged, reason = state.State(work).args_unchanged("param", args)
    assert not unchanged and "ref_pdb" in reason


def test_f219_relative_vs_absolute_of_same_file_does_not_rerun(
        tmp_path, monkeypatch):
    from molechestra import cli

    work, dir_a = _system_with_ref(tmp_path, monkeypatch)
    args = cli.build_parser().parse_args(
        ["param", "-o", str(work), "--ref-pdb", str(dir_a / "lig.pdb"),
         "--resname", "LIG"])
    assert state.State(work).args_unchanged("param", args) == (True, "")


def test_f219_config_is_only_copied_when_preparing(tmp_path):
    """A later 'analyze --config otro.yaml' overwrote the copy and the deposit
    presented it as the configuration of the run."""
    from molechestra import cli

    work = tmp_path / "sis"
    prep = tmp_path / "prep.yaml"
    prep.write_text("ph: 7.4\n")
    other = tmp_path / "otro.toml"
    other.write_text("x = 1\n")
    for cmd, cfg in (("param", prep), ("analyze", other)):
        args = cli.build_parser().parse_args(
            [cmd, "-o", str(work), "--config", str(cfg)])
        pipeline.persist_config(pipeline.make_ctx(args))
    assert (work / "config.yaml").read_text() == "ph: 7.4\n"
    assert not (work / "config.toml").exists()


def test_f219_old_copy_without_recorded_ref_pdb_does_not_count_as_unchanged(
        tmp_path, monkeypatch):
    """Review 2, case A: the last 'param' ran WITHOUT --ref-pdb (with
    lig_ref.pdb) and the copy from an earlier run was left behind. Re-entering
    with --ref-pdb must not give 'unchanged' because of the old copy."""
    from molechestra import cli

    work, dir_a = _system_with_ref(tmp_path, monkeypatch)
    st = state.State(work)
    st.data["stages"]["param"]["args"]["ref_pdb"] = None
    st.data["stages"]["param"]["inputs"] = {"lig_ref.pdb": "x" * 16}
    st.save()
    args = cli.build_parser().parse_args(
        ["param", "-o", str(work), "--ref-pdb", "lig.pdb", "--resname", "LIG"])
    unchanged, reason = state.State(work).args_unchanged("param", args)
    assert not unchanged and "ref_pdb" in reason


def test_f219_param_that_failed_after_copying_does_not_fool_the_skip(
        tmp_path, monkeypatch):
    """Review 2, case B: a run with Y copied Y over ref_param.pdb and aborted
    before recording. Re-entering with Y has to re-run: what was recorded (X)
    is what counts, not what is on disk."""
    from molechestra import cli

    work, dir_a = _system_with_ref(tmp_path, monkeypatch)
    y = tmp_path / "y.pdb"
    y.write_text("OTRA GEOMETRIA\n")
    inputs.persist(work, y, inputs.REF_PARAM_STEM, stage="param", what="x")
    args = cli.build_parser().parse_args(
        ["param", "-o", str(work), "--ref-pdb", str(y), "--resname", "LIG"])
    assert not state.State(work).args_unchanged("param", args)[0]
