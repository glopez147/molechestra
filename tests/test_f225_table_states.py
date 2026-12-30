"""F225-F228: an assembly table row without a value has THREE states.

The assembly table is the reproducibility checklist that goes into the
supplementary material, so every row has to tell the truth about the system:

  * **not recorded** ("no registrado"): the value should be in some file of the
    system and is not. It is a DEBT and has to appear in the missing-items footer.
  * **none** ("ninguno"): the stage measured it and the answer is zero (an
    empty list). It is a RESULT: not a debt and it does NOT go to the footer.
  * **not applicable** ("no aplica"): the question makes no sense for this
    system (the metal-ion model of a system without metals). Not a debt either.

Until F225 all three fell into the same box ("not recorded") and, on top of
that, the empty lists did not appear in the footer: the table contradicted its
own footer and declared a reproducibility hole where the truth was "none"
(`SG-SG pairs detected | not recorded` in a system without disulfides).

This also protects that the force field of the published cofactor does not
come out "not recorded" (F227) and that booleans do not come out as `True` in
the Spanish text (F228).

Pure Python: AmberTools is not needed.
"""
from __future__ import annotations

import re

from molechestra.assembly import _NAMES, _ROT, assembly_markdown, assembly_table
from test_assembly import _system

SECTIONS = ("sistema", "campos_de_fuerza", "protonacion", "dinamica")


def _rows(md: list[str]) -> dict[str, str]:
    """The `| label | value |` rows of the markdown, as {label: value}."""
    out = {}
    for ln in md:
        m = re.match(r"\|([^|]+)\|([^|]*)\|$", ln)
        if m and m.group(1).strip() not in ("---", "item", "file"):
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _footer(md: list[str], lang: str) -> str:
    falt = _ROT[lang]["falt"]
    return next((ln for ln in md if ln.startswith(falt)), "")


# --------------------------------------------------------------------------- #
# F225: empty list = "none"                                                    #
# --------------------------------------------------------------------------- #
def test_f225_an_empty_list_says_none_and_is_not_missing(tmp_path):
    """The real 3ZDN system has no disulfides (`"disulfides": []` in
    state.json) and the table said `SG-SG pairs detected | not recorded`."""
    state_data = _system(tmp_path)
    pr = state_data["stages"]["protonate"]["extra"]
    pr["disulfides"] = []
    pr["forced"] = []
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")

    assert t["protonacion"]["disulfuros"] == []
    assert "protonacion.disulfuros" not in t["faltantes"]
    assert "protonacion.forzados" not in t["faltantes"]
    assert "protonacion.disulfuros" in t["ninguno"]

    for lang in ("es", "en"):
        md = assembly_markdown(t, lang)
        rows = _rows(md)
        for k in ("disulfuros", "forzados"):
            assert rows[_NAMES[lang][k]] == _ROT[lang]["ninguno"]
            assert rows[_NAMES[lang][k]] != _ROT[lang]["nr"]


def test_f225_a_truly_missing_value_is_still_missing(tmp_path):
    """What is in no file has to keep hurting."""
    t = assembly_table(tmp_path, {"stages": {}}, None)
    assert "dinamica.termostato" in t["faltantes"]
    assert "dinamica.termostato" not in t.get("ninguno", [])
    md = assembly_markdown(t, "es")
    assert _rows(md)[_NAMES["es"]["termostato"]] == _ROT["es"]["nr"]
    assert _NAMES["es"]["termostato"] in _footer(md, "es")


def test_f225_the_missing_footer_lists_exactly_the_unrecorded_rows(
        tmp_path):
    """Consistency, generic: the footer and the rows have to say the same.

    It walks ALL the rows of the four sections; if tomorrow a new row comes
    out "not recorded" without entering the footer (or the other way round),
    this test finds it without a hand-written list."""
    state_data = _system(tmp_path)
    state_data["stages"]["protonate"]["extra"]["disulfides"] = []
    state_data["stages"]["md-inputs"]["extra"]["thermostat"] = None
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    for lang in ("es", "en"):
        md = assembly_markdown(t, lang)
        rows = _rows(md)
        nr = {et for et, v in rows.items() if v == _ROT[lang]["nr"]}
        footer = _footer(md, lang)
        named = {et for et in rows if et in footer}
        assert nr, "the test case has to have some real missing item"
        assert nr == named, (
            f"{lang}: 'not recorded' rows {sorted(nr)} != footer "
            f"{sorted(named)}")


def test_f225_the_empty_prmtop_count_is_not_missing_either(tmp_path):
    """What `conteo_prmtop` already did right (a prmtop without any alternative
    state is "none", not a debt), now through the general path."""
    state_data = _system(tmp_path)
    from test_assembly import _prmtop
    _prmtop(tmp_path / "SOLO.prmtop", ["MET", "ALA", "WAT"])
    t = assembly_table(tmp_path, state_data, tmp_path / "SOLO.prmtop")
    assert t["protonacion"]["conteo_prmtop"] == {}
    assert "protonacion.conteo_prmtop" not in t["faltantes"]
    rows = _rows(assembly_markdown(t, "en"))
    assert rows[_NAMES["en"]["conteo_prmtop"]] == _ROT["en"]["ninguno"]


# --------------------------------------------------------------------------- #
# F226: without crystal metals, the ion model does NOT APPLY                  #
# --------------------------------------------------------------------------- #
def test_f226_without_metals_the_metal_ion_model_does_not_apply(tmp_path):
    """`s09_tleap` writes `ion_model: None` when the system has no metals
    (`ion_model if <metals> else None`): the key is there, the value is not.
    That is not a debt, it is that the question does not apply."""
    state_data = _system(tmp_path)
    assert state_data["stages"]["tleap"]["extra"]["ion_model"] is None
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert "campos_de_fuerza.modelo_iones_metalicos" not in t["faltantes"]
    assert "campos_de_fuerza.modelo_iones_metalicos" in t["no_aplica"]
    for lang in ("es", "en"):
        rows = _rows(assembly_markdown(t, lang))
        assert (rows[_NAMES[lang]["modelo_iones_metalicos"]]
                == _ROT[lang]["na"])


def test_f226_if_tleap_did_not_run_the_ion_model_is_still_missing(tmp_path):
    """Without the key in state.json nobody measured anything: that IS a debt."""
    t = assembly_table(tmp_path, {"stages": {}}, None)
    assert "campos_de_fuerza.modelo_iones_metalicos" in t["faltantes"]
    assert "campos_de_fuerza.modelo_iones_metalicos" not in t["no_aplica"]


def test_f226_with_metals_the_model_used_is_shown(tmp_path):
    state_data = _system(tmp_path)
    state_data["stages"]["tleap"]["extra"]["ion_model"] = "1264"
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert t["campos_de_fuerza"]["modelo_iones_metalicos"] == "1264"
    assert "campos_de_fuerza.modelo_iones_metalicos" not in t["no_aplica"]
    rows = _rows(assembly_markdown(t, "es"))
    assert rows[_NAMES["es"]["modelo_iones_metalicos"]] == "1264"


def _with_metal_site(state_data, package="zaff"):
    state_data["stages"]["separate"] = {"extra": {
        "apo": False, "structural_ions": {},
        "metal_sites": [{"paquete": package, "descripcion": "Zn(His)3",
                         "carga": 2, "ligandos": ["HIS A94"]}]}}
    return state_data


def test_f226_a_bonded_metal_site_does_not_vanish_from_the_table(tmp_path):
    """Scientific review of F226: the metal of a BONDED site (ZAFF, Fe4S4,
    MCPB, the Fe of a haem) does NOT go into `ions_xtal.pdb` (`s01_separate`:
    "the metal of a BONDED site already comes in with its site"), so
    `ion_model` stays empty even though the system DOES have metals. If
    "metal-ion parameters (Li/Merz) | not applicable" were the only row that
    mentions them, the reader of the supplementary would conclude there are
    no metals."""
    state_data = _with_metal_site(_system(tmp_path))
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert t["campos_de_fuerza"]["sitios_metalicos"] == {"zaff": 1}
    for lang in ("es", "en"):
        rows = _rows(assembly_markdown(t, lang))
        assert rows[_NAMES[lang]["sitios_metalicos"]] == "zaff 1"
        # the Li/Merz one still says those parameters were not used, which is
        # true, but it is no longer the only row that talks about metals
        assert (rows[_NAMES[lang]["modelo_iones_metalicos"]]
                == _ROT[lang]["na"])


def test_f226_without_metal_sites_the_row_says_none(tmp_path):
    state_data = _system(tmp_path)
    state_data["stages"]["separate"] = {"extra": {"apo": False,
                                              "metal_sites": []}}
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert t["campos_de_fuerza"]["sitios_metalicos"] == {}
    assert "campos_de_fuerza.sitios_metalicos" in t["ninguno"]
    rows = _rows(assembly_markdown(t, "en"))
    assert rows[_NAMES["en"]["sitios_metalicos"]] == _ROT["en"]["ninguno"]


def test_f226_without_the_key_the_metal_sites_are_missing(tmp_path):
    """An old run (without the key) measured nothing: that IS a debt."""
    t = assembly_table(tmp_path, {"stages": {}}, None)
    assert t["campos_de_fuerza"]["sitios_metalicos"] is None
    assert "campos_de_fuerza.sitios_metalicos" in t["faltantes"]


# --------------------------------------------------------------------------- #
# F227: the cofactor force field on the recommended path                     #
# --------------------------------------------------------------------------- #
def test_f227_the_published_cofactor_ff_comes_from_the_recorded_origin(tmp_path):
    """With `--cofactor nadph-ryde`, `s06_param` does not re-parameterise and
    does not write `meta.cofactor_ff`; the value that DID stay on disk is
    `tleap.extra.cofactor_ff_origin` (the family the published set was
    developed on)."""
    state_data = _system(tmp_path)
    state_data["meta"].pop("cofactor_ff", None)
    state_data["stages"]["tleap"]["extra"]["cofactor_ff_origin"] = "ff94"
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert t["campos_de_fuerza"]["cofactor"] == "ff94"
    assert "campos_de_fuerza.cofactor" not in t["faltantes"]
    rows = _rows(assembly_markdown(t, "en"))
    assert rows[_NAMES["en"]["cofactor"]] == "ff94"


def test_f227_what_param_recorded_wins_over_the_origin(tmp_path):
    """If the cofactor was really parameterised, the force field is the one
    `param` recorded, not the family of origin."""
    state_data = _system(tmp_path)
    state_data["meta"]["cofactor_ff"] = "gaff2"
    state_data["stages"]["tleap"]["extra"]["cofactor_ff_origin"] = "ff94"
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert t["campos_de_fuerza"]["cofactor"] == "gaff2"


# --------------------------------------------------------------------------- #
# F228: the booleans                                                           #
# --------------------------------------------------------------------------- #
def test_f228_booleans_do_not_appear_in_english_in_the_spanish_text(
        tmp_path):
    state_data = _system(tmp_path)
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert t["dinamica"]["hmr"] is True
    es = _rows(assembly_markdown(t, "es"))
    en = _rows(assembly_markdown(t, "en"))
    assert es[_NAMES["es"]["hmr"]] == "si"
    assert en[_NAMES["en"]["hmr"]] == "yes"
    assert "True" not in "\n".join(assembly_markdown(t, "es"))


def test_f228_a_false_boolean_is_not_mistaken_for_a_missing_value(tmp_path):
    state_data = _system(tmp_path)
    state_data["stages"]["tleap"]["extra"]["hmr"] = False
    (tmp_path / "validation.json").write_text("{}", encoding="utf-8")
    t = assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")
    assert t["dinamica"]["hmr"] is False
    assert "dinamica.hmr" not in t["faltantes"]
    for lang, txt in (("es", "no"), ("en", "no")):
        assert _rows(assembly_markdown(t, lang))[_NAMES[lang]["hmr"]] == txt
