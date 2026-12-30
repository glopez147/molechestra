"""F403: declare in `methods` that the metal charge comes from an UNRESTRAINED
RESP fit and that the ESP determines it poorly.

Decision of 2026-11-25: leave the unrestrained RESP as it is and declare it.
What is measured and has to be declared:
  - F400: moving the Fe of the haem c by 1.14 e changes the quality of the fit
    by 1.13 % (stage 1) and stage 2 IMPROVES: the ESP does not determine that
    charge.
  - F401: on the Fe-S clusters it does restrain it (+5 to +20 %/e).
  - F402: the Mulliken of our own calculation (+1.392 for the haem of 1HRC)
    does not match the reference one (+0.666), which uses a basis with an ECP.
  - Henriques et al. 2013 impose Mulliken for this reason; molechestra does not.
"""
from __future__ import annotations

import pytest

from molechestra.methods import Data, _text


def _state(**extra):
    """A system with an MCPB metal site. `methods` reads it from
    meta.mcpb_sitio (written by s06_param) and from the sites of the state."""
    site = {"species": "haem c", "optimised": False,
             "constants": "2", "water_angle": "seminario",
             "units": ["HC1", "FE1"]}
    site.update(extra)
    return {"version": 1,
            "meta": {"mcpb_site": site},
            "stages": {
                "separate": {"status": "done", "args": {}, "extra": {
                    "metal_sites": [{"paquete": "mcpb",
                                     "descripcion": "haem c"}]}},
                "tleap": {"status": "done", "args": {}, "extra": {
                    "n_waters": 100, "water": "tip3p", "protein_ff": "ff14SB",
                    "box_shape": "oct", "buffer": 10.0}},
                "param": {"status": "done", "args": {}, "extra": {
                    "charge": 0, "resname": "LIG", "ff": "gaff2",
                    "charge_model": "abcg2"}}}}


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f403_methods_declares_the_free_fit_and_its_limit(tmp_path, lang):
    """The text that goes into the paper has to say that the metal charge is
    a free fit and that the ESP determines a buried atom poorly."""
    state = _state(mulliken_metales={"FE": [1.392154]})
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])

    low = text.lower()
    assert "resp" in low
    if lang == "es":
        assert "sin restringir" in low or "libre" in low
        assert "enterrado" in low
    else:
        assert "unrestrained" in low or "free" in low
        assert "buried" in low
    # the measured number, which is what backs the declaration
    assert "1.13" in text or "1,13" in text or "1 %" in text


def test_f403_it_reports_the_mulliken_of_the_same_calculation(tmp_path):
    """The most useful thing for a reader: the alternative value, from the
    SAME calculation."""
    state = _state(mulliken_metales={"FE": [1.392154]})
    text = " ".join(_text(Data(tmp_path, state, "en"), "en")[0])
    assert "1.392" in text
    assert "Mulliken" in text


def test_f403_without_the_mulliken_it_still_declares_the_limit(tmp_path):
    """A run older than F402 has no Mulliken: the limitation is declared all
    the same, without inventing a number."""
    state = _state()
    text = " ".join(_text(Data(tmp_path, state, "en"), "en")[0])
    assert "buried" in text.lower()
    assert "Mulliken" not in text or "1.392" not in text


def test_f403_a_system_without_a_metal_site_says_nothing_of_this(tmp_path):
    """Guard: the declaration must not show up where there is no metal
    site."""
    state = {"version": 1, "stages": {"param": {"status": "done", "args": {},
             "extra": {"charge": 0, "resname": "LIG", "ff": "gaff2",
                       "charge_model": "abcg2"}}}}
    text = " ".join(_text(Data(tmp_path, state, "en"), "en")[0])
    assert "buried" not in text.lower()
    assert "Mulliken" not in text
