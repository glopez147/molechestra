"""F213: METODOS.en.md (today METHODS.en.md) came out half in Spanish.

`assembly._NOMBRES["en"]` (today `_NAMES`) translated 12 keys out of ~37: the
others fell back to the raw name (`proteina`, `cargas ligando`, `termostato`,
`produccion ns por replica`...). The header of the versions table was also
hard-coded in Spanish, the type column said `minimizacion` and the missing
items came out as dotted keys (`campos_de_fuerza.modelo_iones_metalicos`). It
is the deliverable a paper reviewer reads.

The test that matters is the **generic** one: it fails on any new key added to
the table without a translation, not against a hand-written list.

Pure Python: AmberTools is not needed.
"""
from __future__ import annotations

import re

from molechestra.assembly import _NAMES, _ROT, assembly_markdown, assembly_table
from test_assembly import _system

SECTIONS = ("sistema", "campos_de_fuerza", "protonacion", "dinamica")
LANGUAGES = ("es", "en")


def _table(tmp_path):
    state_data = _system(tmp_path)
    return assembly_table(tmp_path, state_data, tmp_path / "SYS.prmtop")


def test_f213_every_table_key_has_a_name_in_both_languages(
        tmp_path):
    """Generic on purpose: if tomorrow a row is added to the assembly table
    and not translated, this test finds it."""
    t = _table(tmp_path)
    keys = {k for sec in SECTIONS for k in t[sec]}
    for lang in LANGUAGES:
        missing = sorted(keys - set(_NAMES[lang]))
        assert not missing, f"{lang}: keys without a name -> {missing}"


def test_f213_no_row_of_the_english_markdown_falls_back_to_the_raw_name(tmp_path):
    """The same, but on the text: it also covers a `names.get(k, k)` that
    slips through."""
    t = _table(tmp_path)
    md = assembly_markdown(t, "en")
    end = md.index("")  # the item|value table starts after the header
    labels = [m.group(1).strip() for ln in md[end:]
                 if (m := re.match(r"\|([^|]+)\|[^|]*\|$", ln))]
    labels = [e for e in labels if e not in ("---", "item")]
    allowed = set(_NAMES["en"].values())
    assert labels and set(labels) <= allowed, \
        f"untranslated rows: {sorted(set(labels) - allowed)}"


def test_f213_the_versions_table_header_is_translated(tmp_path):
    t = _table(tmp_path)
    en = "\n".join(assembly_markdown(t, "en"))
    es = "\n".join(assembly_markdown(t, "es"))
    assert "| program | version | path |" in en
    assert "| programa | version | ruta |" in es
    assert "| programa |" not in en


def test_f213_the_type_of_each_stage_is_translated(tmp_path):
    t = _table(tmp_path)
    en = "\n".join(assembly_markdown(t, "en"))
    assert "minimization" in en and "minimizacion" not in en
    # the JSON is not translated: it is the table's internal vocabulary
    assert t["etapas"][0]["tipo"] == "minimizacion"
    assert "minimizacion" in "\n".join(assembly_markdown(t, "es"))


def test_f213_the_missing_items_come_out_translated_too(tmp_path):
    """`campos_de_fuerza.modelo_iones_metalicos` is not something to paste
    into a manuscript."""
    t = assembly_table(tmp_path, {"stages": {}}, None)
    assert "campos_de_fuerza.modelo_iones_metalicos" in t["faltantes"]
    en = "\n".join(assembly_markdown(t, "en"))
    assert "campos_de_fuerza.modelo_iones_metalicos" not in en
    assert _ROT["en"]["falt"] in en
    assert _NAMES["en"]["modelo_iones_metalicos"] in en
