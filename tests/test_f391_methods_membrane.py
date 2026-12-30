"""F391: `methods` described a bilayer system as a water box.

`--membrane` (2026-11-20, PROJECT.md 5.30) records `membrana`, `lipidos`,
`lipid_ff` and `residuos_lipidicos` in the tleap stage, and the methods text
read none of them: it wrote "solvated in a truncated octahedron of TIP3P water
with a 10 A buffer", which is what a water-box run looks like. That text goes
into a paper.
"""
from __future__ import annotations

import pytest

from molechestra.methods import CITATIONS, Data, _text

MEMBRANE_STATE = {
    "version": 1,
    "stages": {"tleap": {"status": "done", "args": {}, "extra": {
        "membrane": True,
        "lipids": "POPC:POPE",
        "lipid_ratio": "9:1",
        "lipid_ff": "lipid21",
        # F392: MODULAR residues (a POPC is PC + PA + OL), not {lipid: n}
        "lipid_residues": {"OL": 242, "PA": 220, "PC": 220, "PE": 22},
        "phosphorus_per_leaflet": [121, 121],
        "leaflet_separation": 38.4,
        "preoriented": False,
        "packmol_box": [80.0, 80.0, 100.0],
        "prmtop_box": [79.4, 79.4, 99.1],
        "n_waters": 9000, "salt_mM": 150.0, "salt_cation": "K+",
        "salt_anion": "Cl-", "water": "tip3p", "protein_ff": "ff14SB",
    }}},
}


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f391_methods_says_it_is_a_bilayer_and_which_lipids(tmp_path, lang):
    paragraphs, cited = _text(Data(tmp_path, MEMBRANE_STATE, lang), lang)
    text = " ".join(paragraphs)

    # it is a bilayer, not a box of water around the complex
    assert "Lipid21" in text
    assert "POPC" in text and "POPE" in text
    assert "9:1" in text
    assert "121 + 121" in text                     # phosphorus per leaflet
    if lang == "es":
        assert "bicapa" in text.lower()
        assert "octaedro truncado" not in text.lower()
    else:
        assert "bilayer" in text.lower()
        assert "truncated octahedron" not in text.lower()

    # and it cites what built and parameterised it
    assert "lipid21" in cited and "packmol-memgen" in cited


def test_f391_the_membrane_citations_reach_the_methods_registry():
    """They lived in membrane.CITATIONS with their DOI and _add_external_
    citations() did not read that module."""
    for key in ("lipid21", "packmol-memgen", "packmol", "memembed"):
        assert key in CITATIONS, key
        # F392 (B2): flattened to a string, like every other citation
        assert isinstance(CITATIONS[key], str) and "doi" in CITATIONS[key]


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f391_a_water_box_is_still_described_as_a_water_box(tmp_path, lang):
    """Guard: the branch must not leak into the normal (non-membrane) run."""
    state = {"version": 1, "stages": {"tleap": {"status": "done", "args": {},
             "extra": {"n_waters": 17044, "buffer": 10.0, "water": "tip3p",
                       "protein_ff": "ff14SB", "box_shape": "oct",
                       "salt_mM": 150.0, "salt_cation": "Na+",
                       "salt_anion": "Cl-"}}}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert "Lipid21" not in text
    if lang == "es":
        assert "octaedro truncado" in text.lower()
    else:
        assert "truncated octahedron" in text.lower()
