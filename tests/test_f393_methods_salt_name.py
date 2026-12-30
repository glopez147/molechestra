"""F393: methods named the background salt "NaCl" whatever --salt-cation /
--salt-anion said, so a KCl box (what the membrane module recommends) was
reported as NaCl."""
from __future__ import annotations

import copy

from molechestra.methods import Data, _text

BASE = {
    "version": 1,
    "stages": {"tleap": {"status": "done", "args": {}, "extra": {
        "n_waters": 9000, "nacl_pairs": 25, "salt_mM": 150.0,
        "salt_cation": "Na+", "salt_anion": "Cl-", "water": "tip3p",
        "protein_ff": "ff14SB", "buffer": 10.0,
    }}},
}


def _txt(tmp_path, cation, anion, lang):
    st = copy.deepcopy(BASE)
    ex = st["stages"]["tleap"]["extra"]
    ex["salt_cation"], ex["salt_anion"] = cation, anion
    return " ".join(_text(Data(tmp_path, st, lang), lang)[0])


def test_f393_una_caja_de_kcl_no_se_reporta_como_nacl(tmp_path):
    for lang, word in (("en", "KCl pairs"), ("es", "pares de KCl")):
        text = _txt(tmp_path, "K+", "Cl-", lang)
        assert word in text
        assert "NaCl" not in text


def test_f393_la_sal_por_defecto_sigue_siendo_nacl(tmp_path):
    assert "25 NaCl pairs" in _txt(tmp_path, "Na+", "Cl-", "en")
    assert "25 pares de NaCl" in _txt(tmp_path, "Na+", "Cl-", "es")


def test_f393_otro_anion_tambien_cambia_la_formula(tmp_path):
    assert "25 CsBr pairs" in _txt(tmp_path, "Cs+", "Br-", "en")


MEMB = {
    "version": 1,
    "stages": {"tleap": {"status": "done", "args": {}, "extra": {
        "membrane": True, "lipids": "POPS", "lipid_ff": "lipid21",
        "phosphorus_per_leaflet": [100, 100], "n_waters": 9000,
        # the pairs go in the fixture so that the "NaCl" of the sentence that
        # reports them is exercised too (scientific review of 2026-12-23)
        "nacl_pairs": 25,
        "salt_mM": 150.0, "salt_cation": "Na+", "salt_anion": "Cl-",
        "water": "tip3p", "protein_ff": "ff14SB",
    }}},
}


def _memb(tmp_path, anionic, lang, cation="Na+", anion="Cl-",
          water="tip3p", pairs=25, salt_mM=150.0):
    st = copy.deepcopy(MEMB)
    ex = st["stages"]["tleap"]["extra"]
    if anionic is not None:
        ex["fully_anionic"] = anionic
    ex["salt_cation"], ex["salt_anion"], ex["water"] = cation, anion, water
    ex["nacl_pairs"], ex["salt_mM"] = pairs, salt_mM
    return " ".join(_text(Data(tmp_path, st, lang), lang)[0])


def test_f393_la_bicapa_enteramente_anionica_se_declara(tmp_path):
    assert "entirely anionic" in _memb(tmp_path, True, "en")
    assert "enteramente anionica" in _memb(tmp_path, True, "es")


def test_f393_una_bicapa_amortiguada_no_lleva_la_advertencia(tmp_path):
    for flag in (False, None):
        assert "anionic" not in _memb(tmp_path, flag, "en")


def test_f393_la_advertencia_anionica_nombra_la_sal_real(tmp_path):
    """The sentence that declares the entirely anionic bilayer is ABOUT the
    counterion and named none: with `--salt-cation K+` (what the membrane
    module itself recommends) the published text read "recommends K+ ...,
    which molechestra does not apply on its own", so the reader concluded there
    was no K+ in the run."""
    for lang in ("en", "es"):
        text = _memb(tmp_path, True, lang, cation="K+", anion="Cl-")
        assert "KCl" in text
        assert "NaCl" not in text


def test_f393_la_advertencia_anionica_da_el_alcance_de_la_medicion(tmp_path):
    # Lipid21, quoted in molechestra/membrane.py and in counterion_warning itself:
    # "during validation runs of anionic lipids using either K+, Na+, or Ca2+
    # counterions and JC parameters, bilayers were observed to condense".
    # With K+ the measurement STILL applies (what changes is Aqvist/ff99 vs
    # JC), and the published text has to say so.
    assert "K+, Na+ or Ca2+" in _memb(tmp_path, True, "en", cation="K+")
    assert "K+, Na+ o Ca2+" in _memb(tmp_path, True, "es", cation="K+")


def test_f393_la_advertencia_con_limerz_tambien_nombra_la_sal(tmp_path):
    # F665 branch (OPC/OPC3 -> Li/Merz ions): same defect, same fix
    for lang, scope in (("en", "K+, Na+ or Ca2+"), ("es", "K+, Na+ o Ca2+")):
        text = _memb(tmp_path, True, lang, cation="K+", water="opc")
        assert "Li/Merz" in text
        assert "KCl" in text
        assert scope in text


def test_f393_sin_sal_de_fondo_el_texto_no_la_declara(tmp_path):
    """Scientific review of 2026-12-23: `--salt-mM 0` is supported (cli.py,
    "0 = only neutralise, no background salt") and so is a box left without
    pairs because there were too few waters (s09_tleap warns). The sentence
    said "counterions and background salt" anyway, while the next sentence
    reported no pairs: the paragraph contradicted itself."""
    for lang, no_salt, both in (
            ("en", "no background salt", "come from that salt"),
            ("es", "no lleva sal de fondo", "como la sal de fondo")):
        text = _memb(tmp_path, True, lang, cation="K+", pairs=0, salt_mM=0.0)
        assert "KCl" in text          # the salt chosen is still named
        assert no_salt in text
        assert both not in text


def test_f393_sin_el_dato_de_los_pares_no_se_afirma_ni_una_cosa_ni_la_otra(
        tmp_path):
    # an old state.json with no `nacl_pairs`: neither claim can be made
    st = copy.deepcopy(MEMB)
    ex = st["stages"]["tleap"]["extra"]
    ex["fully_anionic"], ex["salt_cation"] = True, "K+"
    del ex["nacl_pairs"]
    text = " ".join(_text(Data(tmp_path, st, "en"), "en")[0])
    assert "KCl" in text
    assert "no background salt" not in text
    assert "come from that salt" not in text


def test_f393_tleap_guarda_la_advertencia_en_el_estado(tmp_path,
                                                      monkeypatch):
    """F925: by running the stage (faked), not by reading its source. The
    counterion warning of the composition reaches state.json as
    `fully_anionic`, and is logged."""
    from tleap_stage_harness import run_membrane

    warned = run_membrane(tmp_path / "w", monkeypatch,
                          warning="ANIONIC-STAND-IN")
    assert warned.extra["fully_anionic"] is True
    assert any("ANIONIC-STAND-IN" in m for m in warned.log)
    quiet = run_membrane(tmp_path / "q", monkeypatch, warning=None)
    assert quiet.extra["fully_anionic"] is False
