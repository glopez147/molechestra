"""F405: the keys of `state.json` were Spanish in the parts that touch metal
sites, membranes and the QM summary.

The public version is 100 % English (decision of 2026-11-25), and `state.json`
is a file users open. New runs write English; old runs keep working because
`state_keys` translates them on load, the same idea as
`analysis/legacy_keys.py` for `summary.json` (F281) and `paths.legacy()` for
file names.

Only KEYS are renamed, never values.
"""
from __future__ import annotations

import json

import pytest

from molechestra import state_keys
from molechestra.state import State

#: a state.json as it was written before F405 (the 8 keys a real MCPB run has,
#: plus the membrane ones of a bilayer run)
OLD = {
    "version": 1,
    "meta": {
        "mcpb_sitio": {
            "especie": "haem c",
            "unidades": ["HC1", "FE1"],
            "optimizado": False,
            "constantes": "2",
            "angulo_agua": "seminario",
            "transferido_de": {"origen": "w_2CTH", "que": "cargas"},
            "ezaff_fuera": None,
            "hemos_transferidos": {"origen": "HEC1", "a": ["HEC2"]},
        },
        "membrana": "POPC",
        "membrana_caja": [80.0, 80.0, 95.0],
    },
    "stages": {
        "tleap": {"status": "done", "args": {}, "extra": {
            "membrana": True,
            "lipidos": "POPC:POPE",
            "residuos_lipidicos": {"PC": 198, "PE": 22},
            "caja_packmol": [80.0, 80.0, 100.0],
            "caja_prmtop": [79.4, 79.4, 99.1],
            "carga_no_estandar": 0,
            "peor_contacto": 2.1,
            "pares_bajo_tolerancia": 0,
            "fosforos_por_monocapa": [110, 110],
            "separacion_monocapas": 38.4,
            "asimetrica": False,
            "n_waters": 9000,
        }},
    },
}


def test_f405_the_table_has_no_duplicates_and_no_identities():
    """Guard on the table itself: a key cannot map to two things, and an
    entry that renames nothing is noise."""
    assert state_keys.KEYS, "the table is empty"
    for old, new in state_keys.KEYS.items():
        assert old != new, f"{old} maps to itself"
        assert old.strip() and new.strip()
    # no new key is also an old key (that would translate twice)
    assert not (set(state_keys.KEYS) & set(state_keys.KEYS.values())), \
        "a destination key is also a source key: translating twice"


def test_f405_an_old_state_is_read_in_english(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps(OLD), encoding="utf-8")
    st = State(tmp_path)

    site = st.data["meta"]["mcpb_site"]
    assert site["species"] == "haem c"
    assert site["units"] == ["HC1", "FE1"]
    assert site["optimised"] is False
    assert site["water_angle"] == "seminario"
    assert "especie" not in site and "unidades" not in site

    extra = st.data["stages"]["tleap"]["extra"]
    assert extra["membrane"] is True
    assert extra["lipids"] == "POPC:POPE"
    assert extra["lipid_residues"] == {"PC": 198, "PE": 22}
    assert extra["phosphorus_per_leaflet"] == [110, 110]
    assert extra["leaflet_separation"] == 38.4
    assert extra["asymmetric"] is False
    assert extra["n_waters"] == 9000          # untouched


def test_f405_values_are_never_translated(tmp_path):
    """A value that happens to look like an old key stays as it is."""
    data = {"version": 1, "stages": {"separate": {"status": "done", "args": {},
            "extra": {"especie": "especie", "chains": "unidades"}}}, "meta": {}}
    (tmp_path / "state.json").write_text(json.dumps(data), encoding="utf-8")
    extra = State(tmp_path).data["stages"]["separate"]["extra"]
    assert extra["species"] == "especie"
    assert extra["chains"] == "unidades"


def test_f405_translating_twice_changes_nothing(tmp_path):
    once = state_keys.translate(json.loads(json.dumps(OLD)))
    twice = state_keys.translate(json.loads(json.dumps(once)))
    assert once == twice


def test_f405_a_current_state_is_untouched(tmp_path):
    """A run written after F405 passes through without changes."""
    new = state_keys.translate(json.loads(json.dumps(OLD)))
    assert state_keys.translate(json.loads(json.dumps(new))) == new


def test_f405_the_writers_use_english(tmp_path):
    """The code must not write the old keys any more."""
    import pathlib
    import re

    #: these own the QM summary and metal_mcpb's internal dicts, which are
    #: NOT renamed (see the docstring of molechestra/state_keys.py): the state
    #: copies their values under English keys and reads the source by its own
    #: name
    OWN_THEIR_KEYS = {"state_keys.py", "mcpb.py", "metal_mcpb.py",
                      "mcpb_worker.py", "resp_worker.py"}
    bad = {}
    for f in pathlib.Path("molechestra").rglob("*.py"):
        if "__pycache__" in str(f) or f.name in OWN_THEIR_KEYS:
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        for old in state_keys.KEYS:
            # as a literal dict key or a set_meta kwarg
            if re.search(rf'"{old}"\s*:', txt) or \
                    re.search(rf'\b{old}\s*=', txt):
                bad.setdefault(f.name, []).append(old)
    assert not bad, f"old keys still written: {bad}"


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f405_methods_reads_an_old_state(tmp_path, lang):
    """The point of the whole thing: an old run still produces its methods."""
    from molechestra.methods import Data, _text

    data = state_keys.translate(json.loads(json.dumps(OLD)))
    data["stages"]["tleap"]["extra"].update(
        {"water": "tip3p", "protein_ff": "ff14SB", "lipid_ff": "lipid21"})
    text = " ".join(_text(Data(tmp_path, data, lang), lang)[0])
    assert "POPC" in text and "Lipid21" in text
