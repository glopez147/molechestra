"""F215 and F216: two defects in the `molechestra methods` text.

* **F215**: the versions table came out TWICE in the same METODOS.md (today
  METHODS.md): the one emitted by `markdown_armado` (today
  `assembly_markdown`, `### Software versions`) and an identical one that
  `methods.py` appended below. In 3ZDN_RR_loopv2_m1 that was 24 repeated rows.
* **F216**: the solute-image separation sentence read
  `validation["periodic_image"]["min_gap_A"]`, but the key `validate` writes
  is `min_image_gap`: the sentence was NEVER emitted.

Pure Python: AmberTools is not needed.
"""
from __future__ import annotations

import json

from test_assembly import _ctx, _system


def _methods(tmp_path, lang="en"):
    from molechestra.methods import methods_cmd

    state_data = _system(tmp_path)
    ctx = _ctx(tmp_path, lang=lang)
    ctx.state.data.update(state_data)
    methods_cmd(ctx)
    return (tmp_path / f"METHODS.{lang}.md").read_text(encoding="utf-8")


def test_f216_the_solute_image_separation_appears_in_the_text(tmp_path):
    """The value is in validation.json (min_image_gap = 21.3 A in the fixture)
    and the table has it: the paragraph has to have it too."""
    txt = _methods(tmp_path, "en")
    assert "minimum distance between the solute and its periodic image" in txt
    assert "21.3 A" in txt


def test_f216_in_spanish_too(tmp_path):
    txt = _methods(tmp_path, "es")
    assert "separacion minima entre el soluto y su imagen periodica" in txt
    assert "21,3 A" in txt or "21.3 A" in txt


def test_f216_without_the_value_nothing_is_written(tmp_path):
    """If validate did not measure the periodic image, the paragraph stays
    silent: there is no default to put."""
    from molechestra.methods import Data, _text

    _system(tmp_path)
    val = json.loads((tmp_path / "validation.json").read_text(
        encoding="utf-8"))
    del val["periodic_image"]["min_image_gap"]
    (tmp_path / "validation.json").write_text(json.dumps(val),
                                              encoding="utf-8")
    state_data = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    text = " ".join(_text(Data(tmp_path, state_data, "en"), "en")[0])
    assert "periodic image" not in text


def test_f215_the_versions_table_appears_only_once(tmp_path):
    txt = _methods(tmp_path, "en")
    # the binary's row with its version and path: one, not two
    assert txt.count("| pmemd.cuda | 24 |") == 1
    assert txt.count("`/x/pmemd.cuda`") == 1
    assert txt.count("| tleap | AmberTools 26 |") == 1


def test_f215_what_was_only_in_the_second_table_is_not_lost(tmp_path):
    """Removing the repeated table must keep the code digest, the Python
    modules and the GPU, which the assembly table does not have."""
    state_data = _system(tmp_path)
    env = json.loads((tmp_path / "environment" / "versions.json").read_text(
        encoding="utf-8"))
    env["mdprep"]["codigo"]["n_archivos"] = 77
    env["modulos"] = {"rdkit": "2024.03.5"}
    env["python"] = {"version": "3.11.9"}
    env["gpu"] = {"modelo": "RTX 2080 SUPER", "memoria": "8 GB",
                  "driver": "550.54"}
    (tmp_path / "environment" / "versions.json").write_text(json.dumps(env),
                                                            encoding="utf-8")
    from molechestra.methods import methods_cmd
    ctx = _ctx(tmp_path, lang="en")
    ctx.state.data.update(state_data)
    methods_cmd(ctx)
    txt = (tmp_path / "METHODS.en.md").read_text(encoding="utf-8")
    assert "rdkit 2024.03.5" in txt and "3.11.9" in txt
    assert "RTX 2080 SUPER" in txt and "550.54" in txt
    assert "77 files" in txt
    assert txt.count("| pmemd.cuda | 24 |") == 1
