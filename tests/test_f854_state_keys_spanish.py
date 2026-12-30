"""F854: the migration of `state.json` to English was left half done.

F405 translated the keys of the metal site and the bilayer. Two groups were
left behind, and `state.json` is a file users open:

  * `meta.etapas_omitidas`, the table of stages that did not run and why
    (F165 `--no-ligand`, F840 `--lig-in-str`);
  * the sub-keys of the modified-residue plan under
    `stages.separate.extra.modified_residues` (`politica`, `padre`, `unidad`,
    `libreria`), which `methods` reads to write what was done to each one.

Same mechanism as F405: new runs write English and `state_keys` translates an
old state on load, so nothing that already ran is lost. The plan keys go in
`NESTED` and not in the global table, because `unidad` and `padre` mean other
things in the metal sites and in the hydrogens of `modres_param`, which are
other dictionaries and are not touched.

Only KEYS are renamed, never values.
"""
from __future__ import annotations

import json

import pytest

from molechestra import modres, pipeline, state_keys
from molechestra.state import State

#: a `state.json` as it was written before F854
OLD = {
    "version": 1,
    "meta": {
        "no_ligand": True,
        "etapas_omitidas": {"dock": "system without a ligand (--no-ligand)",
                            "ligprep": "system without a ligand (--no-ligand)"},
    },
    "stages": {
        "separate": {"status": "done", "args": {}, "extra": {
            "modified_residues": [
                {"chain": "A", "resseq": 66, "icode": "", "codigo": "SEP",
                 "padre": "SER", "politica": "amber", "unidad": "SEP",
                 "libreria": "phosaa", "carga": -2, "variante": None},
                {"chain": "A", "resseq": 90, "icode": "", "codigo": "MSE",
                 "padre": "MET", "politica": "convertir", "unidad": "MET",
                 "libreria": None, "carga": 0, "variante": None},
            ],
            # NOT a plan: the metal site ligands keep their own key (another
            # dictionary, see the docstring of state_keys.py)
            "metal_sites": [{"ligandos": [{"unidad": "HC1", "atom": "SG"}]}],
        }},
    },
}


def test_f854_the_tables_stay_consistent():
    assert state_keys.KEYS["etapas_omitidas"] == "skipped_stages"
    plan = state_keys.NESTED["modified_residues"]
    assert plan == {"politica": "policy", "padre": "parent",
                    "unidad": "unit", "libreria": "library"}
    # a nested rename must not collide with the global table
    for old, new in plan.items():
        assert state_keys.KEYS.get(old) in (None, new)


def test_f854_an_old_state_is_read_in_english(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps(OLD), encoding="utf-8")
    data = State(tmp_path).data

    skipped = data["meta"]["skipped_stages"]
    assert set(skipped) == {"dock", "ligprep"}
    assert "etapas_omitidas" not in data["meta"]

    plans = data["stages"]["separate"]["extra"]["modified_residues"]
    assert [p["policy"] for p in plans] == ["amber", "convertir"]
    assert [p["parent"] for p in plans] == ["SER", "MET"]
    assert [p["unit"] for p in plans] == ["SEP", "MET"]
    assert [p["library"] for p in plans] == ["phosaa", None]
    for p in plans:
        assert not {"politica", "padre", "unidad", "libreria"} & set(p)
        assert p["codigo"] and p["chain"]          # untouched


def test_f854_the_plan_keys_are_renamed_only_inside_the_plan(tmp_path):
    """`unidad` is the metal-site ligand's key too, and that one stays."""
    (tmp_path / "state.json").write_text(json.dumps(OLD), encoding="utf-8")
    sites = State(tmp_path).data["stages"]["separate"]["extra"]["metal_sites"]
    assert sites[0]["ligandos"][0]["unidad"] == "HC1"


def test_f854_translating_twice_changes_nothing():
    once = state_keys.translate(json.loads(json.dumps(OLD)))
    assert state_keys.translate(json.loads(json.dumps(once))) == once


def test_f854_values_that_look_like_keys_are_not_translated(tmp_path):
    data = {"version": 1, "meta": {}, "stages": {"separate": {
        "status": "done", "args": {},
        "extra": {"modified_residues": [{"codigo": "politica",
                                         "politica": "unidad"}]}}}}
    (tmp_path / "state.json").write_text(json.dumps(data), encoding="utf-8")
    plan = State(tmp_path).data["stages"]["separate"]["extra"][
        "modified_residues"][0]
    assert plan["codigo"] == "politica" and plan["policy"] == "unidad"


def test_f854_an_old_modres_json_is_read(tmp_path):
    """`modres.json` on disk carries the same plans and is read by
    'protonate', 'param' and 'tleap' long after 'separate' wrote it."""
    f = tmp_path / "modres.json"
    f.write_text(json.dumps(OLD["stages"]["separate"]["extra"]
                            ["modified_residues"]), encoding="utf-8")
    plans = modres.load(f)
    assert [p["policy"] for p in plans] == ["amber", "convertir"]
    assert plans[0]["library"] == "phosaa" and plans[0]["unit"] == "SEP"
    assert "politica" not in plans[0]


def test_f854_what_separate_writes_is_read_back_unchanged(tmp_path):
    f = tmp_path / "modres.json"
    plans = state_keys.translate(json.loads(json.dumps(
        OLD["stages"]["separate"]["extra"]["modified_residues"])),
        "modified_residues")
    modres.save(f, plans)
    assert modres.load(f) == plans


def test_f854_the_writers_use_english():
    """The code must not write the old `meta` key any more."""
    import pathlib
    import re

    bad = [f.name for f in pathlib.Path("molechestra").rglob("*.py")
           if "__pycache__" not in str(f)
           and f.name != "state_keys.py"
           and re.search(r'"etapas_omitidas"|\betapas_omitidas\s*=',
                         f.read_text(encoding="utf-8", errors="ignore"))]
    assert not bad, f"the old key is still written in {bad}"
    assert pipeline.SKIPPED_STAGES_KEY == "skipped_stages"


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f854_methods_reads_an_old_state(tmp_path, lang):
    """The point of the whole thing: an old run still produces its methods,
    with the same sentence about its modified residues."""
    from molechestra.methods import Data, _text

    old = json.loads(json.dumps(OLD))
    text = " ".join(_text(Data(tmp_path, old, lang), lang)[0])
    assert "SEP" in text and "MSE" in text
