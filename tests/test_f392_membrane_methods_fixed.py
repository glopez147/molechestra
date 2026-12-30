"""F392: what the scientific review of F391 found, with the keys the pipeline
REALLY records.

The first version of the membrane paragraph claimed a lipid count that does not
exist: `residuos_lipidicos` holds Lipid21's MODULAR residues (a POPC is written
as PC + PA + OL, membrane.py:391), so summing them triples the number and names
acyl tails as if they were lipids. And membrane.CITATIONS had another shape
than methods.CITATIONS, so the References section printed a Python dict.
"""
from __future__ import annotations

import pytest

from molechestra.methods import CITATIONS, Data, _text

#: 230 POPC: what a real run records (PROJECT.md 5.30, 1AFO: 230 POPC,
#: monolayers of 115 + 115)
REAL_POPC = {
    "version": 1,
    "stages": {"tleap": {"status": "done", "args": {}, "extra": {
        "membrane": True, "lipids": "POPC", "lipid_ratio": None,
        "lipid_ff": "lipid21",
        "lipid_residues": {"OL": 230, "PA": 230, "PC": 230},
        "phosphorus_per_leaflet": [115, 115],
        "leaflet_separation": 38.4,
        "packmol_box": [88.0, 88.0, 92.0],
        "prmtop_box": [88.78, 88.78, 90.86],
        "preoriented": False,
        "n_waters": 9000, "salt_mM": 150.0, "salt_cation": "K+",
        "salt_anion": "Cl-", "water": "tip3p", "protein_ff": "ff14SB",
    }}},
}


def _txt(tmp_path, state, lang="en"):
    return " ".join(_text(Data(tmp_path, state, lang), lang)[0])


def test_f392_it_does_not_invent_a_lipid_count(tmp_path):
    """B1: 230 POPC must never be reported as 690 lipids, and PC/PA/OL must
    not be called lipids: they are Lipid21's modular residues."""
    text = _txt(tmp_path, REAL_POPC)
    assert "690" not in text
    assert "115 + 115" in text or "115 and 115" in text
    # if the modular breakdown appears, it is named for what it is
    if "PA" in text:
        assert "modular" in text.lower()


def test_f392_it_reports_the_leaflets_that_were_measured(tmp_path):
    """What molechestra MEASURES is the phosphorus per leaflet and their separation
    (membrane.count_leaflets), which is what an area-per-lipid comparison
    against Table 3 of Lipid21 needs."""
    for lang, mark in (("en", "leaflet"), ("es", "monocapa")):
        text = _txt(tmp_path, REAL_POPC, lang)
        assert mark in text.lower()
        assert "38.4" in text or "38,4" in text


def test_f392_it_gives_the_box_that_is_actually_simulated(tmp_path):
    """R3: `caja_prmtop` is the cell that runs; `caja_packmol` is internal QC
    and does NOT go into the paper."""
    text = _txt(tmp_path, REAL_POPC)
    assert "88.78" in text and "90.86" in text
    assert "92.0" not in text          # the packmol box stays out


def test_f392_memembed_is_cited_only_when_it_ran(tmp_path):
    """R4: by default molechestra orients the protein with MEMEMBED (it is only
    skipped with --membrane-preoriented), so the citation was inverted."""
    _, cited = _text(Data(tmp_path, REAL_POPC, "en"), "en")
    assert "memembed" in cited
    assert "MEMEMBED" in _txt(tmp_path, REAL_POPC)

    pre = {"version": 1, "stages": {"tleap": dict(
        REAL_POPC["stages"]["tleap"],
        extra=dict(REAL_POPC["stages"]["tleap"]["extra"], preoriented=True))}}
    text, cited = _text(Data(tmp_path, pre, "en"), "en")
    assert "memembed" not in cited
    assert "already" in " ".join(text).lower()


def test_f392_tip3p_is_declared_as_what_it_is(tmp_path):
    """R1: Lipid21 does not 'use' a water model; it was parameterised and
    validated with TIP3P (membrane.py:23-29). That is the citable claim."""
    text = _txt(tmp_path, REAL_POPC)
    assert "parameterised and validated" in text.lower()
    es = _txt(tmp_path, REAL_POPC, "es")
    assert "parametrizado y validado" in es.lower()


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f392_the_md_text_says_the_coupling_is_semi_isotropic(tmp_path, lang):
    """R2: ntp=3 (x-y coupled, z free) is THE specific claim of a membrane
    paper and molechestra imposes it (s11_mdinputs: ntp = 3 if membrane)."""
    state = {"version": 1, "stages": {"md-inputs": {
        "status": "done", "args": {}, "extra": {
            "temp": 303.0, "dt_ps": 0.002, "thermostat": "langevin",
            "barostat": "berendsen", "gamma_ln": 2.0, "replicas": 3,
            "prod_ns": 100.0, "seeds": [1, 2, 3], "heat_ps": 100.0,
            "eq_ps": 500.0, "eq_stages": [5.0, 2.0, 1.0, 0.5, 0.0],
            "ntp": 3, "membrane": True}}}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    if lang == "es":
        assert "semi-isotropico" in text.lower() or "semiisotropico" in text.lower()
    else:
        assert "semi-isotropic" in text.lower()


def test_f392_every_citation_is_a_string(tmp_path):
    """B2: membrane.CITATIONS is {key: {texto, doi}} and methods.CITATIONS is
    {key: str}; without flattening, the References section printed the repr of
    a dict."""
    for key, value in CITATIONS.items():
        assert isinstance(value, str), f"{key} is {type(value).__name__}"
    for key in ("lipid21", "packmol-memgen", "packmol", "memembed"):
        assert key in CITATIONS
        assert "doi" in CITATIONS[key].lower()


def test_f392_the_references_section_has_no_python_dict(tmp_path):
    """The end to end of B2: the rendered markdown."""
    from molechestra import methods
    md = methods.render(Data(tmp_path, REAL_POPC, "en"), "en") \
        if hasattr(methods, "render") else None
    if md is None:
        pytest.skip("methods.render is not the entry point")
    assert "{'texto'" not in md and '{"texto"' not in md
