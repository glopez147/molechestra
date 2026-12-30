"""F347-F350: state on disk that one bad step could destroy or not produce.

* **F347**: `state.json` was written in place and, if it could not be read,
  the run went on "from a clean state": the next save wiped the history.
* **F348**: `bundle --force` deleted whatever `--bundle-dir` pointed to, the
  work dir included (`--bundle-dir .`).
* **F349**: `run_modes.sh` wrote `--salt`, which argparse rejects as
  ambiguous (`--salt-mM/--salt-cation/--salt-anion`).
* **F350**: `pockets --structure X.cif` converted the CIF onto `full.pdb`,
  the file `separate` may already have replaced with the modelled loops.

Pure Python: AmberTools is not needed.
"""
from __future__ import annotations

import json
import shlex

import pytest

from molechestra.errors import PreflightError


# --------------------------------------------------------------------- F347
def test_state_save_is_atomic(tmp_path, monkeypatch):
    """A save cut short (disk full, process killed) must leave the previous
    state.json intact: write to a temporary file and rename it."""
    from molechestra import state as st

    s = st.State(tmp_path)
    s.data["stages"]["separate"] = {"status": "done"}
    s.save()
    before = (tmp_path / "state.json").read_text(encoding="utf-8")

    def boom(*a, **k):
        raise OSError("disk full")

    s.data["stages"]["dock"] = {"status": "done"}
    # the dump fails half-way: the real file must not be touched
    monkeypatch.setattr(st.json, "dumps", boom)
    with pytest.raises(OSError):
        s.save()
    monkeypatch.undo()
    assert (tmp_path / "state.json").read_text(encoding="utf-8") == before

    # and a successful save goes through os.replace from a temporary file
    calls = []
    real_replace = st.os.replace

    def spy(src, dst):
        calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(st.os, "replace", spy)
    s.save()
    assert calls and calls[0][1] == str(tmp_path / "state.json")
    assert calls[0][0] != calls[0][1]
    assert not list(tmp_path.glob("state.json.tmp*"))
    assert "dock" in json.loads(
        (tmp_path / "state.json").read_text(encoding="utf-8"))["stages"]


def test_unreadable_state_aborts(tmp_path):
    """An unreadable state.json is NOT a clean start: the next save would wipe
    the history. It is kept aside and the run stops, saying how to recover."""
    from molechestra.state import State

    (tmp_path / "state.json").write_text('{"stages": {"separate": ',
                                         encoding="utf-8")
    with pytest.raises(PreflightError, match="state.json"):
        State(tmp_path)
    kept = list(tmp_path.glob("state.json.corrupt.*"))
    assert len(kept) == 1
    assert kept[0].read_text(encoding="utf-8") == '{"stages": {"separate": '


def test_f347_main_reports_unreadable_state_with_exit_2(tmp_path):
    """The abort reaches the user as a clean PreflightError (exit 2) and not
    as an 'Unexpected error' with a traceback: building the Ctx (which loads
    state.json) is inside main's try."""
    from molechestra import cli

    (tmp_path / "state.json").write_text('{"stages": ', encoding="utf-8")
    rc = cli.main(["methods", "-o", str(tmp_path)])
    assert rc == 2
    log = next((tmp_path / "logs").glob("molechestra_*.log")).read_text(
        encoding="utf-8")
    assert "Traceback" not in log
    assert "state.json" in log


# --------------------------------------------------------------------- F348
def test_bundle_force_refuses_work_dir(tmp_path):
    from test_assembly import _ctx, _system

    from molechestra.bundle import bundle_cmd

    _system(tmp_path)
    marker = tmp_path / "precious.txt"
    marker.write_text("x", encoding="utf-8")
    for given in (".", str(tmp_path), str(tmp_path.parent)):
        with pytest.raises(PreflightError, match="bundle"):
            bundle_cmd(_ctx(tmp_path, bundle_dir=given, force=True))
        assert marker.is_file() and (tmp_path / "state.json").is_file()

    # a folder that is not a bundle (no marker, no CHECKSUMS) is not deleted
    other = tmp_path / "notes"
    other.mkdir()
    (other / "a.txt").write_text("x", encoding="utf-8")
    with pytest.raises(PreflightError, match="bundle"):
        bundle_cmd(_ctx(tmp_path, bundle_dir="notes", force=True))
    assert (other / "a.txt").is_file()

    # a bundle it made itself IS replaced with --force
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    bundle_cmd(_ctx(tmp_path, system_name="X", force=True))
    assert (tmp_path / "bundle_X" / "CHECKSUMS.sha256").is_file()


# --------------------------------------------------------------------- F349
def _commands(script: str) -> list[list[str]]:
    """The `molechestra ...` commands of a bash script, continuations joined."""
    joined = script.replace("\\\n", " ")
    return [shlex.split(line.strip())[1:] for line in joined.splitlines()
            if line.strip().startswith("molechestra ")]


def test_run_modes_script_parses(tmp_path):
    """Each command written by `molechestra modes` must be accepted by the real
    parser, with every argument REPEAT copies from state.json."""
    from test_block_f import _ctx

    from molechestra.cli import build_parser
    from molechestra.modes import REPEAT, _script

    ctx = _ctx(tmp_path)
    values = {"salt_mM": "150.0", "buffer": "10.0", "water": "tip3p",
              "protein_ff": "ff14SB", "cof_reactive": "C4N",
              "lig_reactive": "C1", "cofactor_resname": "NDP",
              "cofactor_lib_resname": "NDP"}
    stages = ctx.state.data["stages"]
    for stage, dest in ((r[0], r[1]) for r in REPEAT):
        stages.setdefault(stage, {}).setdefault("args", {})[dest] = \
            values.get(dest, "x")
    modes = [{"modo": i, "sembrar": i, "n_poses": 1, "afinidad": -7.0,
              "dist_reactiva": 4.0} for i in (1, 2)]
    dst = _script(ctx, modes)
    cmds = _commands(dst.read_text(encoding="utf-8"))
    assert any(c[0] == "all" for c in cmds)
    parser = build_parser()
    for argv in cmds:
        ns = parser.parse_args(argv)      # SystemExit(2) if a flag is wrong
        if argv[0] == "all":
            assert ns.salt_mM == 150.0
            assert ns.cof_reactive == "C4N"


# --------------------------------------------------------------------- F350
def test_pockets_cif_does_not_overwrite_full_pdb(tmp_path, monkeypatch):
    """`pockets --structure X.cif` converts the CIF to its own file, never on
    top of `full.pdb` (which `separate` may have replaced with loops)."""
    import argparse

    from molechestra import pockets as pk
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    full = tmp_path / "full.pdb"
    full.write_text("ATOM modelled loops\n", encoding="utf-8")
    cif = tmp_path / "X.cif"
    cif.write_text("data_X\n", encoding="utf-8")
    seen = {}

    def fake_run(cmd, **k):
        seen["out"] = cmd[-1]
        open(cmd[-1], "w").write("ATOM converted\n")

    def fake_find(protein, work, **k):
        seen["protein"] = str(protein)
        raise PreflightError("stop here")

    monkeypatch.setattr(pk, "run", fake_run)
    monkeypatch.setattr(pk, "find_pockets", fake_find)
    args = argparse.Namespace(output=str(tmp_path), protein=None,
                              structure=str(cif), pockets=None,
                              pocket_pad=None, pocket_min_score=None)
    paths = Paths(tmp_path)
    ctx = Ctx(args=args, paths=paths, state=State(tmp_path), work=tmp_path)
    with pytest.raises(PreflightError, match="stop here"):
        pk.pockets_cmd(ctx)
    assert full.read_text(encoding="utf-8") == "ATOM modelled loops\n"
    assert seen["out"] == str(paths.pockets_input_pdb)
    assert seen["protein"] == str(paths.pockets_input_pdb)
