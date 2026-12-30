"""F212: the docking seed did not end up in `state.json`.

`s05_dock` left the effective seed in `dock_energies.json`
(`seed_effective`) but not in the stage's `extra`, which is where
`molechestra methods` builds the text from. Result: the docking paragraph left out
the seed (and the `exhaustiveness`) right on the project's reproducibility
invariant ("fixed seeds, Vina 42").

Pure Python: `_dock_one` is replaced, Vina is not needed.
"""
from __future__ import annotations

import json


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _run_dock(tmp_path, monkeypatch, **kw):
    from molechestra import s05_dock
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "work"
    work.mkdir()
    (work / "receptor.pdbqt").write_text("x", encoding="utf-8")
    (work / "lig.pdbqt").write_text("x", encoding="utf-8")
    (work / "center.json").write_text(json.dumps({
        "center": [0, 0, 0],
        "candidates": [{"rank": 1, "center": [0, 0, 0], "box": [20, 20, 20],
                        "source": "fpocket #1"}]}), encoding="utf-8")

    seen = []

    def fake_dock_one(receptor, ligand, center, box, dp, seed, out):
        seen.append(seed)
        out.write_text("POSES\n", encoding="utf-8")
        # the last run is the best: that way the winning seed is not the base one
        return [-6.0 - 0.1 * len(seen), -5.0]

    monkeypatch.setattr(s05_dock, "_dock_one", fake_dock_one)
    base = {"box": None, "exhaustiveness": None, "poses": None, "seed": None,
            "sf": None, "dock_preset": "legacy"}
    base.update(kw)
    ctx = Ctx(args=_Args(**base), paths=Paths(work), state=State(work),
              work=work)
    s05_dock.dock(ctx)
    state_data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    return work, state_data["stages"]["dock"]["extra"], seen


def test_f212_the_seed_and_exhaustiveness_end_up_in_state_json(
        tmp_path, monkeypatch):
    from molechestra import dockparams

    work, extra, _ = _run_dock(tmp_path, monkeypatch)
    assert extra["seed"] == dockparams.DockParams().seed       # 42
    assert extra["exhaustiveness"] == \
        dockparams.PRESETS["legacy"]["exhaustiveness"]
    # what was already written to dock_energies.json has to match
    energies = json.loads((work / "dock_energies.json").read_text(encoding="utf-8"))
    assert energies["params"]["seed"] == extra["seed"]
    assert energies["seed_effective"] == extra["seed_effective"]


def test_f212_the_command_line_seed_is_the_one_recorded(
        tmp_path, monkeypatch):
    _, extra, seen = _run_dock(tmp_path, monkeypatch, seed=7,
                                    dock_preset="exhaustive")
    assert extra["seed"] == 7
    assert seen[0] == 7                     # the first run uses the base seed
    # with several runs the winner has its own derived seed
    assert extra["seed_effective"] == seen[-1]
    assert extra["seed_effective"] != extra["seed"]


def test_f212_the_methods_text_declares_the_recorded_seed(
        tmp_path, monkeypatch):
    """Proof that the gap was closed end to end: with the extra recorded,
    `molechestra methods` can now write the seed."""
    from molechestra.methods import Data, _text

    work, extra, _ = _run_dock(tmp_path, monkeypatch, seed=42)
    state_data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    text = " ".join(_text(Data(work, state_data, "en"), "en")[0])
    assert "seed 42" in text
    assert f"exhaustiveness {extra['exhaustiveness']}" in text
