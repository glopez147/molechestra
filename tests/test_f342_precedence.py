"""F342-F344: precedence of the argument layers on re-entry and the Paths
that follow what was inherited.

Invariant (PROJECT.md §2.6): flags > state.json > --config > library
(--cofactor) > defaults. Before F342 `cli.main` merged --config and the
library BEFORE inheriting from state.json, and since every layer only fills
what is still None, a --config silently beat the state.json of the system.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from molechestra import cli, pipeline


def _state(work: Path, stages: dict, meta: dict | None = None) -> None:
    work.mkdir(parents=True, exist_ok=True)
    data = {"version": 1, "stages": {}, "meta": meta or {}}
    for i, (stage, args) in enumerate(stages.items(), 1):
        data["stages"][stage] = {"status": "done", "seq": i, "outputs": {},
                                 "args": args}
    data["seq"] = len(stages)
    (work / "state.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def captured(monkeypatch):
    """main() up to the stage, without running it: keeps the ctx it got."""
    seen: dict = {}

    def _fake_run_stage(stage, ctx):
        seen["stage"] = stage
        seen["args"] = ctx.args
        seen["paths"] = ctx.paths
        ctx.state.record(stage)

    monkeypatch.setattr(pipeline, "run_stage", _fake_run_stage)
    monkeypatch.setattr(cli, "check_dock_waters", lambda ctx: None)
    return seen


def _config(monkeypatch, tmp_path, values: dict) -> str:
    """A --config file; its content is injected (PyYAML/tomllib may be
    missing on the test machine, the parsing is not what is tested here)."""
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("# injected by the test\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_config", lambda path: dict(values))
    return str(cfg)


def test_reentry_state_json_beats_config(tmp_path, monkeypatch, captured):
    """The reproduction of the audit: state.json with salt 100 / ter and a
    config with 150 / warn. It came out 150 / warn."""
    work = tmp_path / "w"
    _state(work, {"tleap": {"salt_mM": "100.0", "on_gaps": "ter"}})
    cfg = _config(monkeypatch, tmp_path, {"salt_mM": 150, "on_gaps": "warn",
                                          "buffer": 12.0})
    rc = cli.main(["tleap", "-o", str(work), "--config", cfg])
    assert rc == 0
    a = captured["args"]
    assert a.salt_mM == 100.0          # state.json beats --config
    assert a.on_gaps == "ter"
    assert a.buffer == 12.0            # what state.json lacks, the config fills


def test_reentry_flag_beats_state_json_and_config(tmp_path, monkeypatch,
                                                  captured):
    work = tmp_path / "w"
    _state(work, {"tleap": {"salt_mM": "100.0", "on_gaps": "ter"}})
    cfg = _config(monkeypatch, tmp_path, {"salt_mM": 150})
    rc = cli.main(["tleap", "-o", str(work), "--config", cfg,
                   "--salt-mM", "50"])
    assert rc == 0
    assert captured["args"].salt_mM == 50.0
    assert captured["args"].on_gaps == "ter"


def test_reentry_all_from_state_json_beats_config(tmp_path, monkeypatch,
                                                  captured):
    """The same through `all --from` (the path of F46)."""
    work = tmp_path / "w"
    _state(work, {"tleap": {"salt_mM": "100.0", "on_gaps": "ter"}})
    cfg = _config(monkeypatch, tmp_path, {"salt_mM": 150, "on_gaps": "warn"})
    rc = cli.main(["all", "-o", str(work), "--config", cfg,
                   "--from", "tleap", "--to", "tleap"])
    assert rc == 0
    assert captured["args"].salt_mM == 100.0
    assert captured["args"].on_gaps == "ter"


def _library(tmp_path) -> Path:
    from molechestra.paramcache import ParamLibrary
    prep = tmp_path / "x.prep"
    prep.write_text("prep\n", encoding="utf-8")
    lib = tmp_path / "lib"
    ParamLibrary(lib).store_cofactor("mycof", prep=prep, lib_resname="NPH")
    return lib


def test_reentry_state_json_beats_library(tmp_path, monkeypatch, captured):
    """A --cofactor that arrives from the --config is the library layer: what
    the system already ran with (state.json) wins over it."""
    lib = _library(tmp_path)
    work = tmp_path / "w"
    _state(work, {"tleap": {"cofactor_lib_resname": "OLD"}})
    cfg = _config(monkeypatch, tmp_path, {"cofactor": "mycof",
                                          "params_dir": str(lib)})
    rc = cli.main(["tleap", "-o", str(work), "--config", cfg])
    assert rc == 0
    assert captured["args"].cofactor_lib_resname == "OLD"


def test_reentry_cofactor_flag_expands_as_a_flag(tmp_path, monkeypatch,
                                                 captured):
    """--cofactor typed on the command line is a flag: what the library
    derives from it is not overridden by the old state.json (changing the
    cofactor on re-entry keeps working as before F342)."""
    lib = _library(tmp_path)
    work = tmp_path / "w"
    _state(work, {"tleap": {"cofactor_lib_resname": "OLD"}})
    rc = cli.main(["tleap", "-o", str(work), "--cofactor", "mycof",
                   "--params-dir", str(lib)])
    assert rc == 0
    assert captured["args"].cofactor_lib_resname == "NPH"


def test_reentry_paths_follow_inherited_resname(tmp_path, captured):
    """F343: Paths was built with `args.resname or 'LIG'` BEFORE inheriting:
    a re-entry without --resname looked for LIG.lib instead of SUB.lib."""
    work = tmp_path / "w"
    _state(work, {"ligprep": {"resname": "SUB"}})
    rc = cli.main(["tleap", "-o", str(work)])
    assert rc == 0
    assert captured["args"].resname == "SUB"
    assert captured["paths"].lig == "SUB"
    assert captured["paths"].lig_lib.name == "SUB.lib"


def test_reentry_paths_follow_inherited_resname_with_all_from(tmp_path,
                                                              captured):
    work = tmp_path / "w"
    _state(work, {"ligprep": {"resname": "SUB"}})
    rc = cli.main(["all", "-o", str(work), "--from", "tleap",
                   "--to", "tleap"])
    assert rc == 0
    assert captured["paths"].lig == "SUB"


def test_reentry_system_name_is_persisted_and_inherited(tmp_path, captured):
    """F344: --system-name was not stored anywhere: a later `md-inputs -o X`
    looked for SYS.prmtop instead of ABC.prmtop."""
    work = tmp_path / "w"
    rc = cli.main(["tleap", "-o", str(work), "--system-name", "ABC"])
    assert rc == 0
    assert captured["paths"].sys == "ABC"
    meta = json.loads((work / "state.json").read_text(encoding="utf-8"))["meta"]
    assert meta.get("system_name") == "ABC"

    rc = cli.main(["md-inputs", "-o", str(work)])
    assert rc == 0
    assert captured["args"].system_name == "ABC"
    assert captured["paths"].sys == "ABC"
    assert captured["paths"].prmtop.name == "ABC.prmtop"

    # the command line still wins
    rc = cli.main(["md-inputs", "-o", str(work), "--system-name", "XYZ"])
    assert rc == 0
    assert captured["paths"].sys == "XYZ"


def test_inherit_args_overrides_only_the_layers_below_state_json():
    """The unit under main(): batch/pool copy the args already merged with
    the --config and call `run_all` per system, so the precedence has to
    live in `inherit_args` itself, not in the order of `main`."""
    from types import SimpleNamespace

    class _S:
        data = {"stages": {"tleap": {"args": {"salt_mM": "100.0",
                                               "on_gaps": "ter",
                                               "buffer": "10.0"}}},
                "meta": {}}

    class _Ctx:
        state = _S()
        work = Path(".")
        args = SimpleNamespace(salt_mM=150, on_gaps="warn", buffer=14.0,
                               system_name=None)

    ctx = _Ctx()
    setattr(ctx.args, pipeline.PROVENANCE, {"salt_mM": pipeline.LAYER_CONFIG,
                                       "on_gaps": pipeline.LAYER_LIBRARY})
    pipeline.inherit_args(ctx, ["tleap"])
    assert ctx.args.salt_mM == 100.0          # --config < state.json
    assert ctx.args.on_gaps == "ter"          # library < state.json
    assert ctx.args.buffer == 14.0            # the command line decided
    assert pipeline.provenance(ctx.args)["salt_mM"] == pipeline.LAYER_STATE
