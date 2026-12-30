"""F374-F377: --config, batch and pool.

F374  --config dropped unknown keys without a word and set the raw value
      (no type, no choices); three different text -> value coercers.
F375  batch/pool turned any MolechestraError into PreflightError (exit 2).
F376  the protein stages of pool skipped the checks of `run_all`.
F377  no system of batch/pool kept a copy of the --config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import cli, pipeline, config, inputs
from molechestra.errors import (MolechestraError, PreflightError, StageError,
                           ValidationError)


def _args(*argv):
    return cli.build_parser().parse_args(list(argv))


# --------------------------------------------------------------------------- #
# F374: --config                                                               #
# --------------------------------------------------------------------------- #
def test_config_unknown_key_aborts():
    a = _args("tleap", "-o", "w")
    with pytest.raises(PreflightError) as e:
        config.merge_config_into_args(a, {"sal_typo": 150,
                                          "exhaustivenes": 32})
    msg = str(e.value)
    assert "sal_typo" in msg and "exhaustivenes" in msg
    assert "exhaustiveness" in msg            # did you mean ...?


def test_config_unknown_key_aborts_through_main(tmp_path, monkeypatch,
                                                capsys):
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("# injected\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_config", lambda p: {"on_gap": "ter"})
    rc = cli.main(["tleap", "-o", str(tmp_path / "w"), "--config", str(cfg)])
    assert rc == PreflightError.exit_code
    err = capsys.readouterr().err
    assert "on_gap" in err and "on_gaps" in err


def test_config_value_out_of_choices_aborts():
    a = _args("tleap", "-o", "w")
    with pytest.raises(PreflightError) as e:
        config.merge_config_into_args(a, {"on_gaps": "terr"})
    assert "on_gaps" in str(e.value).replace("-", "_")
    assert "'ter'" in str(e.value)            # suggestion
    assert a.on_gaps is None                  # nothing was applied


def test_config_value_of_wrong_type_aborts():
    a = _args("md-inputs", "-o", "w")
    with pytest.raises(PreflightError):
        config.merge_config_into_args(a, {"replicas": "three"})


def test_config_yaml_boolean_for_a_choice_aborts_with_a_hint():
    """PyYAML reads an unquoted `off` as False: `on_gaps: off` arrived as
    the boolean and was set raw."""
    a = _args("tleap", "-o", "w")
    with pytest.raises(PreflightError) as e:
        config.merge_config_into_args(a, {"on_gaps": False})
    assert "quote" in str(e.value)


def test_config_values_get_the_parser_type():
    a = _args("tleap", "-o", "w")
    config.merge_config_into_args(a, {"salt_mM": 100, "ion_model": 126,
                                      "replicas": "3"})
    assert a.salt_mM == 100.0 and isinstance(a.salt_mM, float)
    assert a.ion_model == "126"               # YAML int -> the choice text
    assert a.replicas == 3 and isinstance(a.replicas, int)


def test_config_switches_on_a_store_true_flag():
    """`hmr: true` was dropped: the flag defaults to False, not None."""
    a = _args("md-inputs", "-o", "w")
    config.merge_config_into_args(a, {"hmr": True})
    assert a.hmr is True


def test_config_key_of_another_subcommand_is_reported_not_fatal():
    """One config for `all` and `analyze`: a key that exists in molechestra but
    not in this subcommand is not an error; it is returned to be logged."""
    a = _args("tleap", "-o", "w")
    ignored = config.merge_config_into_args(a, {"clusters": 5,
                                                "salt_mM": 100})
    assert ignored == ["clusters"]
    assert not hasattr(a, "clusters")
    assert a.salt_mM == 100.0


def test_config_still_records_provenance(tmp_path, monkeypatch):
    seen = {}

    def _fake(stage, ctx):
        seen["args"] = ctx.args
        ctx.state.record(stage)

    monkeypatch.setattr(pipeline, "run_stage", _fake)
    monkeypatch.setattr(cli, "check_dock_waters", lambda ctx: None)
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("# injected\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_config",
                        lambda p: {"salt_mM": 120, "clusters": 4})
    rc = cli.main(["tleap", "-o", str(tmp_path / "w"), "--config", str(cfg)])
    assert rc == 0
    assert seen["args"].salt_mM == 120.0
    assert pipeline.provenance(seen["args"])["salt_mM"] == pipeline.LAYER_CONFIG


#: (dest, text) as it arrives from a TSV cell, a config file or state.json
SAME = [("replicas", "3"), ("salt_mM", "100"), ("on_gaps", "ter"),
        ("ion_model", "126"), ("exhaustiveness", "64")]


def test_the_three_paths_coerce_the_same(tmp_path):
    """--config, the per-protein columns of pool and the state.json
    inheritance go through ONE coercer and give the same values."""
    from molechestra import pool

    # --config
    a = _args("all", "-o", "w")
    config.merge_config_into_args(a, dict(SAME))
    from_config = {k: getattr(a, k) for k, _ in SAME}

    # pool TSV
    (tmp_path / "p.pdb").write_text("END\n", encoding="utf-8")
    tsv = tmp_path / "prot.tsv"
    tsv.write_text("name\tstructure\t" + "\t".join(k for k, _ in SAME)
                   + "\nP1\tp.pdb\t" + "\t".join(v for _, v in SAME) + "\n",
                   encoding="utf-8")
    from_pool = pool.read_proteins(
        SimpleNamespace(proteins_file=str(tsv), proteins_dir=None)
    )[0]["opciones"]

    # state.json
    class _S:
        data = {"stages": {"tleap": {"args": dict(SAME)}}, "meta": {}}

    ctx = SimpleNamespace(state=_S(), work=Path("."),
                          args=SimpleNamespace(system_name=None,
                                               **{k: None for k, _ in SAME}))
    pipeline.inherit_args(ctx, ["tleap"])
    from_state = {k: getattr(ctx.args, k) for k, _ in SAME}

    assert from_config == from_pool == from_state
    for k, _ in SAME:
        assert type(from_config[k]) is type(from_pool[k]) \
            is type(from_state[k]), k


def test_state_json_value_that_no_longer_converts_aborts():
    """Before, the raw string went on (`replicas='tres'`) and broke later,
    far from the cause. Now it aborts saying how to get past it."""
    class _S:
        data = {"stages": {"md-inputs": {"args": {"replicas": "tres"}}},
                "meta": {}}

    ctx = SimpleNamespace(state=_S(), work=Path("w"),
                          args=SimpleNamespace(system_name=None,
                                               replicas=None))
    with pytest.raises(PreflightError) as e:
        pipeline.inherit_args(ctx, ["md-inputs"])
    assert "--replicas" in str(e.value)


def test_coerce_lists():
    acts = config.parser_actions()
    assert config.coerce(acts["extra_ligand"], '["CCO:ETH", "CC:ETA"]',
                         origin="t") == ["CCO:ETH", "CC:ETA"]
    assert config.coerce(acts["extra_ligand"], "CCO:ETH",
                         origin="t") == ["CCO:ETH"]
    assert config.coerce(acts["extra_ligand"], ["CCO:ETH"],
                         origin="t") == ["CCO:ETH"]
    assert config.coerce(acts["resname"], "[not json", origin="t") \
        == "[not json"
    with pytest.raises(PreflightError):
        config.coerce(acts["extra_ligand"], "[not, json]", origin="t")


# --------------------------------------------------------------------------- #
# F375: batch/pool keep the exit code of the cause                             #
# --------------------------------------------------------------------------- #
ERRORS = [PreflightError, StageError, ValidationError, MolechestraError]


def _smi(tmp_path):
    f = tmp_path / "subs.smi"
    f.write_text("CCO ethanol\nCCC propane\n", encoding="utf-8")
    return f


@pytest.mark.parametrize("err", ERRORS)
def test_batch_keeps_the_exit_code_of_the_cause(tmp_path, monkeypatch, err):
    from molechestra.batch import batch_cmd

    def _boom(ctx):
        raise err("stage exploded")

    monkeypatch.setattr(pipeline, "run_all", _boom)
    a = _args("batch", "--smiles-file", str(_smi(tmp_path)),
              "-o", str(tmp_path / "out"))
    with pytest.raises(MolechestraError) as e:
        batch_cmd(SimpleNamespace(args=a))
    assert type(e.value) is err
    assert e.value.exit_code == err.exit_code
    assert "[batch] stopped at 'ethanol'" in str(e.value)
    assert isinstance(e.value.__cause__, err)


def _pool_args(tmp_path, *extra):
    d = tmp_path / "prots"
    d.mkdir(exist_ok=True)
    (d / "P1.pdb").write_text("END\n", encoding="utf-8")
    return _args("batch", "--smiles-file", str(_smi(tmp_path)),
                 "--proteins-dir", str(d), "-o", str(tmp_path / "out"),
                 *extra)


@pytest.mark.parametrize("err", ERRORS)
def test_pool_protein_failure_keeps_the_exit_code(tmp_path, monkeypatch,
                                                  err):
    from molechestra.pool import pool_cmd

    def _boom(*_a, **_k):
        raise err("protein exploded")

    monkeypatch.setattr(pipeline, "run_all", _boom)
    monkeypatch.setattr(pipeline, "run_stage", _boom)
    monkeypatch.setattr(cli, "check_dock_waters", lambda ctx: None)
    a = _pool_args(tmp_path, "--to", "recprep")
    with pytest.raises(MolechestraError) as e:
        pool_cmd(SimpleNamespace(args=a))
    assert type(e.value) is err
    assert e.value.exit_code == err.exit_code
    assert "protein 'P1'" in str(e.value)


@pytest.mark.parametrize("err", ERRORS)
def test_pool_pair_failure_keeps_the_exit_code(tmp_path, monkeypatch, err):
    from molechestra.pool import pool_cmd

    def _boom(ctx):
        raise err("pair exploded")

    monkeypatch.setattr(pipeline, "run_all", _boom)
    a = _pool_args(tmp_path, "--from", "dock")     # no protein stages
    with pytest.raises(MolechestraError) as e:
        pool_cmd(SimpleNamespace(args=a))
    assert type(e.value) is err
    assert e.value.exit_code == err.exit_code
    assert "P1 x ethanol" in str(e.value)


def test_batch_exit_code_through_main(tmp_path, monkeypatch):
    def _boom(ctx):
        raise ValidationError("charge != 0")

    monkeypatch.setattr(pipeline, "run_all", _boom)
    rc = cli.main(["batch", "--smiles-file", str(_smi(tmp_path)),
                   "-o", str(tmp_path / "out")])
    assert rc == ValidationError.exit_code


# --------------------------------------------------------------------------- #
# F376: the protein stages of pool go through the checks of `all`              #
# --------------------------------------------------------------------------- #
@pytest.fixture
def stage_calls(monkeypatch):
    calls: list = []

    def _fake(stage, ctx):
        calls.append((stage, ctx.args))
        ctx.state.record(stage)

    monkeypatch.setattr(pipeline, "run_stage", _fake)
    return calls


def test_pool_dock_waters_checked_before_the_protein(tmp_path, stage_calls):
    """F157 in pool: --dock-waters all without --keep-waters ran separate
    and protonate before anything said so."""
    from molechestra.pool import pool_cmd

    a = _pool_args(tmp_path, "--dock-waters", "all")
    with pytest.raises(PreflightError) as e:
        pool_cmd(SimpleNamespace(args=a))
    assert "--keep-waters" in str(e.value)
    assert stage_calls == []


def test_pool_restraints_checked_before_the_protein(tmp_path, stage_calls,
                                                    monkeypatch):
    from molechestra.pool import pool_cmd

    monkeypatch.setattr(cli, "check_dock_waters", lambda ctx: None)
    a = _pool_args(tmp_path, "--restraint", "notatype :1@CA :2@CA r2=3")
    with pytest.raises(PreflightError):
        pool_cmd(SimpleNamespace(args=a))
    assert stage_calls == []


def test_pool_reentry_inherits_the_protein_arguments(tmp_path, stage_calls,
                                                     monkeypatch):
    """`pool --from protonate` ran the protein stages without what
    state.json recorded (the F46 pattern): on_gaps went back to default."""
    from molechestra.pool import BASE, pool_cmd

    monkeypatch.setattr(cli, "check_dock_waters", lambda ctx: None)
    dbase = tmp_path / "out" / "P1" / BASE
    dbase.mkdir(parents=True)
    (dbase / "state.json").write_text(json.dumps({
        "version": 1, "seq": 1, "meta": {},
        "stages": {"separate": {"status": "done", "seq": 1, "outputs": {},
                                "args": {"on_gaps": "ter"}}}}),
        encoding="utf-8")
    a = _pool_args(tmp_path, "--from", "protonate", "--to", "recprep")
    pool_cmd(SimpleNamespace(args=a))
    assert [s for s, _ in stage_calls] == ["protonate", "recprep"]
    assert all(args.on_gaps == "ter" for _, args in stage_calls)


# --------------------------------------------------------------------------- #
# F377: every system of batch/pool keeps its copy of the --config              #
# --------------------------------------------------------------------------- #
def _cfg(tmp_path) -> Path:
    cfg = tmp_path / "mycfg.toml"
    cfg.write_text("salt_mM = 100\n", encoding="utf-8")
    return cfg


def test_batch_persists_the_config_per_system(tmp_path, monkeypatch):
    from molechestra.batch import batch_cmd

    monkeypatch.setattr(pipeline, "run_all", lambda ctx: None)
    a = _args("batch", "--smiles-file", str(_smi(tmp_path)),
              "-o", str(tmp_path / "out"))
    a.config = str(_cfg(tmp_path))
    batch_cmd(SimpleNamespace(args=a))
    for name in ("ethanol", "propane"):
        copy = inputs.stored_copy(tmp_path / "out" / name, inputs.CONFIG_STEM)
        assert copy is not None, name
        assert copy.read_text(encoding="utf-8") == "salt_mM = 100\n"


def test_pool_persists_the_config_per_system(tmp_path, monkeypatch):
    from molechestra.pool import BASE, pool_cmd

    monkeypatch.setattr(pipeline, "run_all", lambda ctx, **k: None)
    a = _pool_args(tmp_path)
    a.config = str(_cfg(tmp_path))
    pool_cmd(SimpleNamespace(args=a))
    for d in (BASE, "ethanol", "propane"):
        assert inputs.stored_copy(tmp_path / "out" / "P1" / d,
                                  inputs.CONFIG_STEM) is not None, d


def test_store_true_from_state_json_is_typed():
    """argparse.Namespace with a store_true dest: coerce gives a bool."""
    acts = config.parser_actions()
    assert config.coerce(acts["hmr"], "True", origin="t") is True
    assert config.coerce(acts["hmr"], "False", origin="t") is False
    with pytest.raises(PreflightError):
        config.coerce(acts["hmr"], "maybe", origin="t")
    assert isinstance(acts["hmr"], argparse._StoreTrueAction)
