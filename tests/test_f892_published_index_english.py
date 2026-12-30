"""F892: the two `index.json` that ship with the package were in Spanish.

`molechestra/cofactors/published/index.json` is the catalogue of published
parameter sets `--cofactor NAME` resolves, and
`molechestra/cofactors/published/residues/index.json` the one of the modified
amino acids molechestra brings already parameterised. Both ship inside the package
(`package-data` of `pyproject.toml`), both are what somebody who downloads
molechestra opens to find out what is there, and both carried Spanish PROSE and
Spanish KEYS while the public version is 100 % English.

The keys of the cofactor catalogue (`descripcion`, `recomendado`, `retirado`,
`cita`) are translated ON READ as well, the same mechanism as `state_keys` for
`state.json` (F405, F854) and `LIGAND_META_KEYS` for a ligand `meta.json`
(F855): an index.json from before today keeps working.
"""
from __future__ import annotations

import json
import re

import pytest

from molechestra import modres_param, paramcache

SPANISH_KEYS = ("descripcion", "recomendado", "retirado", "cita")

#: words that only occur in Spanish, to read the prose of both files
SPANISH_MARKS = (
    "indice", "paquetes", "parametros", "procedencia", "trampas",
    "archivo", "unidad", "codigo", "verificados", "contando", "sumando",
    "cargas", "leidos", "encabezado", "familia", "campo de fuerza",
    "desarrollo", "avisa", "combina", "mezcla", "practica", "seccion",
    "metodos", "reducido", "oxidado", "coincide", "nombre", "atomos",
    "carga", "variante", "protonacion", "huella", "conectividad",
    "receta", "guardado", "anterior", "geometria", "optimizada", "fase",
    "punto", "unico", "cristal", "adelante", "apunta", "juego", "nivel",
    "existe", "quiere decir", "pueda", "leer", "columna", "aminoacidos",
    "aductos", "covalentes", "distribuyen", "volver", "correr", "literatura",
    "calculo", "teoria", "alternativas", "publicadas", "produccion",
    "desprotonado", "etapas", "puntos", "capas", "grilla", "solo",
    "mismas", "pero", "tambien", "para usar", "esa", "trae", "viene",
    "formato", "convertirlo", "sulfinica", "sulfenica", "aducto",
    "carbamilada", "aldimina", "interna", "metiliden", "topaquinona",
    "dos etapas", "se usa", "hay que", "ver las", "estan en", "antes de",
)


def _packages():
    return paramcache.published_packages(include_retired=True)


def _raw(path):
    if not path.exists():                            # pragma: no cover
        pytest.skip("the published index is not there")
    return json.loads(path.read_text(encoding="utf-8"))


def _strings(obj):
    """Every string VALUE of a nested structure (keys are checked apart)."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def _spanish_in(text: str) -> list[str]:
    """The marks are whole words: `interna` must not fire on `internal`."""
    low = text.lower()
    return sorted({m for m in SPANISH_MARKS
                   if re.search(rf"\b{re.escape(m)}\b", low)})


# --------------------------------------------------------------------------- #
# the table old -> new                                                          #
# --------------------------------------------------------------------------- #
def test_f892_the_table_renames_every_spanish_key():
    table = paramcache.PUBLISHED_INDEX_KEYS
    assert set(table) == set(SPANISH_KEYS)
    for old, new in table.items():
        assert old != new and new.isascii() and new == new.lower()
    # no destination is also a source: translating twice would move it again
    assert not set(table) & set(table.values())


def test_f892_translating_twice_changes_nothing():
    pkg = {"name": "x", "descripcion": "a", "cita": "b", "retirado": None,
           "recomendado": True, "charge": -4}
    once = paramcache.package_in_english(pkg)
    assert paramcache.package_in_english(once) == once
    assert once["description"] == "a" and once["citation"] == "b"
    assert once["recommended"] is True and once["withdrawn"] is None


def test_f892_values_that_look_like_keys_are_not_translated():
    out = paramcache.package_in_english({"descripcion": "retirado",
                                         "note": "cita"})
    assert out["description"] == "retirado" and out["note"] == "cita"


def test_f892_an_old_index_is_read_in_english(tmp_path, monkeypatch):
    """An index.json written before today, with the Spanish keys."""
    pub = tmp_path / "published"
    (pub / "pkg").mkdir(parents=True)
    (pub / "pkg" / "x.lib").write_text("x\n")
    (pub / "index.json").write_text(json.dumps({"packages": [{
        "name": "old-set", "species": "NDP",
        "descripcion": "a published set", "recomendado": True,
        "cita": "Somebody, J. Test 1 (2000) 1", "note": "n",
        "files": {"lib": "pkg/x.lib"}, "lib_resname": "OLD",
        "charge": -4, "n_atoms": 74, "reactive": "C4N",
    }]}), encoding="utf-8")
    monkeypatch.setattr(paramcache, "PUBLISHED", pub)

    p = paramcache.published_packages()[0]
    assert p["description"] == "a published set"
    assert p["recommended"] is True
    assert p["citation"] == "Somebody, J. Test 1 (2000) 1"
    assert p["withdrawn"] is None
    assert not set(p) & set(SPANISH_KEYS)


def test_f892_an_old_index_still_hides_a_withdrawn_set(tmp_path, monkeypatch):
    """The guard that matters: a set with the OLD `retirado` key must keep
    being withheld, or a package with a known defect comes back into the
    listings in silence."""
    pub = tmp_path / "published"
    (pub / "pkg").mkdir(parents=True)
    (pub / "pkg" / "x.lib").write_text("x\n")
    (pub / "index.json").write_text(json.dumps({"packages": [{
        "name": "old-bad", "descripcion": "d", "cita": "c", "note": "n",
        "retirado": "the charges do not add up",
        "files": {"lib": "pkg/x.lib"}, "lib_resname": "BAD", "charge": -1,
    }]}), encoding="utf-8")
    monkeypatch.setattr(paramcache, "PUBLISHED", pub)

    assert paramcache.published_packages() == []
    p = paramcache.published_packages(include_retired=True)[0]
    assert p["withdrawn"] == "the charges do not add up"


# --------------------------------------------------------------------------- #
# what is really shipped                                                        #
# --------------------------------------------------------------------------- #
def test_f892_the_shipped_cofactor_index_has_no_spanish_key():
    data = _raw(paramcache.PUBLISHED / "index.json")
    bad = {}
    for pkg in data.get("packages", []):
        present = set(pkg) & set(SPANISH_KEYS)
        if present:
            bad[pkg.get("name")] = sorted(present)
    assert not bad, f"Spanish keys in the shipped index: {bad}"


def test_f892_the_shipped_cofactor_index_has_no_spanish_prose():
    data = _raw(paramcache.PUBLISHED / "index.json")
    bad = {}
    for s in _strings(data):
        found = _spanish_in(s)
        if found:
            bad[s[:60]] = found
    assert not bad, f"Spanish prose in the shipped index: {bad}"


def test_f892_the_shipped_residue_index_has_no_spanish_prose():
    """Only the PROSE: the keys of this file are the same vocabulary as the
    `meta.json` of each entry and are migrated apart (see the entry)."""
    data = _raw(modres_param.published_dir() / "index.json")
    bad = {}
    for block in (data.get("_comment", []), ):
        for s in _strings(block):
            if _spanish_in(s):
                bad[s[:60]] = _spanish_in(s)
    for r in data.get("residues", []):
        for k in ("descripcion", "nivel_desc", "mejor_publicado"):
            v = r.get(k)
            if isinstance(v, str) and _spanish_in(v):
                bad[f"{r['key']}.{k}"] = _spanish_in(v)
        for k, v in (r.get("qm") or {}).items():
            if isinstance(v, str) and _spanish_in(v):
                bad[f"{r['key']}.qm.{k}"] = _spanish_in(v)
    assert not bad, f"Spanish prose in the shipped residue index: {bad}"


def test_f892_the_writer_of_the_residue_index_writes_english():
    """The trap: the index is REBUILT by `molechestra params --publish`. If the
    writer still wrote the Spanish sentences, the next publication would undo
    the translation without a word."""
    meta = {"unidad": "CSD", "codigo": "CSD", "variante": "sulfinato",
            "carga": -1, "ff": "gaff2", "nivel": "resp",
            "charge_model": "resp", "protein_ff": "ff14SB", "n_atomos": 24,
            "resp_metodo": "hf", "resp_base": "6-31G*",
            "resp_qwt": [0.0005, 0.001], "resp_fijas": ["C", "H", "N", "O"],
            "resp_qm": {"geometria": "none", "capas": [1.4, 1.6, 1.8, 2.0],
                        "densidad": 6.0, "n_puntos": 15600, "psi4": "1.11"}}
    e = modres_param._index_entry(meta, "CSD-x-r3")
    for k in ("descripcion", "nivel_desc"):
        assert not _spanish_in(str(e.get(k) or "")), (k, e.get(k))
    for k, v in e["qm"].items():
        assert not _spanish_in(str(v or "")), (k, v)
    # the numbers of the grid are the ones it was given, untouched
    assert "15600" in e["qm"]["grilla"] and "6.0" in e["qm"]["grilla"]
    assert "[1.4, 1.6, 1.8, 2.0]" in e["qm"]["grilla"]
    assert "[0.0005, 0.001]" in e["qm"]["ajuste"]


def test_f892_what_the_writer_produces_matches_what_is_shipped():
    """Writer and file have to say the same thing: the shipped entries are
    rebuilt from their own `meta.json` and compared field by field."""
    d = modres_param.published_dir()
    data = _raw(d / "index.json")
    for r in data.get("residues", []):
        meta_f = d / r["key"] / "meta.json"
        if not meta_f.exists():                      # pragma: no cover
            continue
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        built = modres_param._index_entry(meta, r["key"])
        for k in ("descripcion", "nivel_desc", "mejor_publicado"):
            assert r.get(k) == built.get(k), (r["key"], k)
        for k in ("ajuste", "grilla", "nivel_teoria"):
            assert (r.get("qm") or {}).get(k) == (built.get("qm") or {}).get(k), \
                (r["key"], k)


def test_f892_the_withdrawn_set_still_aborts_with_its_reason():
    """F119: `--cofactor fadh-stuchebrukhov` has to keep failing, and the
    message has to carry the reason (now in English)."""
    from molechestra.errors import StageError
    assert "fadh-stuchebrukhov" not in {p["name"]
                                        for p in paramcache.published_packages()}
    with pytest.raises(StageError, match="(?i)withdrawn"):
        paramcache.ParamLibrary().find_cofactor("fadh-stuchebrukhov")
    p = next(x for x in _packages() if x["name"] == "fadh-stuchebrukhov")
    assert "-0,997" not in p["withdrawn"]   # the decimal comma went too
    assert "0.997" in p["withdrawn"] and "F119" in p["withdrawn"]


def test_f892_no_number_citation_or_url_changed():
    """Translation, not editing: every numeric token, every DOI and every URL
    of the shipped cofactor index is still there."""
    txt = (paramcache.PUBLISHED / "index.json").read_text(encoding="utf-8")
    for token in ("10.1021/ja993784t", "20251215144543", "20251215140954",
                  "http://amber.manchester.ac.uk/cof/FADH-_inf.html",
                  "http://amber.manchester.ac.uk/cof/fmn_inf.html",
                  "web.archive.org"):
        assert token in txt, token
    pks = {p["name"]: p for p in _packages()}
    # the citations are bibliography: they are not translated
    assert pks["nadph-ryde"]["citation"].startswith("U. Ryde, Proteins 21 (1995) 40-50")
    assert "Pavelites" in pks["nad-walker"]["citation"]
    # and the catalogue did not lose or gain a set
    assert len(pks) == 9
