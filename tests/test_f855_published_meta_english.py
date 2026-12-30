"""F855: the provenance of the 48 published ligands was in Spanish.

`molechestra/cofactors/published/ligands/*/meta.json` is distributed inside the
package: it is what somebody who downloads molechestra reads to find out where the
charges of a ligand come from. It carried Spanish keys (`origen`, `origen_url`,
`origen_cita`, `origen_doi`, `origen_licencia`, `compuesto`) and Spanish
values (`"publicadas (HF/6-31G(d), grilla Merz-Kollman)"`,
`"regenerados por molechestra con gaff2"`), while the public version is 100 %
English.

The keys are translated on read as well, the same idea as `state_keys` for
`state.json` (F405, F854): a library somebody imported before today keeps
working.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from molechestra import paramcache
from molechestra.paramcache import ParamLibrary

SPANISH_KEYS = ("origen", "origen_url", "origen_cita", "origen_doi",
                "origen_licencia", "compuesto", "publicado")

#: the table of compounds that ships with the repository, and the three files
#: that read or write it. `resp_campaign.sh` is the only one that names a
#: column: it compares the first field with it to skip the header.
COMPOUND_TABLE = Path("tools/antimicrobial_library/compuestos.csv")
TABLE_HEADER = ("compound", "smiles", "inchikey", "charge", "n_atoms",
                "frcmod_attn", "key")
TABLE_WRITER = Path("tools/antimicrobial_library/import_compounds.py")
TABLE_READER_SH = Path("tools/validation/resp_vs_published/resp_campaign.sh")
TABLE_READER_PY = Path("tools/validation/resp_vs_published/antimicrobial_campaign.py")


def _shipped():
    d = paramcache.PUBLISHED_LIGANDS
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def test_f855_the_table_renames_every_spanish_key():
    table = paramcache.LIGAND_META_KEYS
    assert set(table) == set(SPANISH_KEYS)
    for old, new in table.items():
        assert old != new and new.isascii() and new == new.lower()
    # no destination is also a source: translating twice would move it again
    assert not set(table) & set(table.values())


def test_f855_an_old_meta_is_read_in_english(tmp_path, monkeypatch):
    pub = tmp_path / "published"
    monkeypatch.setattr(paramcache, "PUBLISHED_LIGANDS", pub / "ligands")
    d = pub / "ligands" / "LIG-OLD-qp0-gaff2"
    d.mkdir(parents=True)
    for suf in (".mol2", ".frcmod", ".lib"):
        (d / f"LIG{suf}").write_text("x\n")
    (d / "meta.json").write_text(json.dumps({
        "resname": "LIG", "charge": 0, "ff": "gaff2",
        "origen": "Antimicrobial Compounds Database",
        "origen_doi": "10.3390/molecules200813997",
        "origen_licencia": "CC BY 4.0",
        "compuesto": "ciprofloxacin"}), encoding="utf-8")

    e = ParamLibrary(tmp_path / "other").find_ligand("LIG-OLD-qp0-gaff2")
    assert e is not None
    assert e.meta["source_doi"] == "10.3390/molecules200813997"
    assert e.meta["source_licence"] == "CC BY 4.0"
    assert e.meta["compound"] == "ciprofloxacin"
    assert e.meta["published"] is True
    assert not set(e.meta) & set(SPANISH_KEYS)
    assert e.meta["resname"] == "LIG"               # untouched


def test_f855_values_that_look_like_keys_are_not_translated():
    meta = {"compuesto": "origen", "note": "compuesto"}
    out = paramcache.meta_in_english(meta)
    assert out["compound"] == "origen" and out["note"] == "compuesto"


def test_f855_translating_twice_changes_nothing():
    meta = {"origen": "a", "origen_cita": "b", "compuesto": "c", "ff": "gaff2"}
    once = paramcache.meta_in_english(meta)
    assert paramcache.meta_in_english(once) == once


# --------------------------------------------------------------------------- #
# what is really shipped                                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not _shipped(), reason="no published ligands")
def test_f855_no_shipped_entry_has_a_spanish_key():
    bad = {}
    for d in _shipped():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        present = set(meta) & set(SPANISH_KEYS)
        if present:
            bad[d.name] = sorted(present)
    assert not bad, f"Spanish keys in {len(bad)} distributed entries"


@pytest.mark.skipif(not _shipped(), reason="no published ligands")
def test_f855_no_shipped_entry_has_a_spanish_value():
    """The values are read by whoever downloads the package, not only the
    keys: `charges_from` is the field that says the charges are theirs."""
    marks = ("publicadas", "regenerados", "agua", "de ellos", "grilla",
             "por molechestra")
    bad = {}
    for d in _shipped():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        for k in ("charges_from", "charges_geometry", "atom_types_from",
                  "frcmod_from"):
            v = meta.get(k)
            if isinstance(v, str) and any(m in v.lower() for m in marks):
                bad.setdefault(d.name, []).append(f"{k}={v}")
    assert not bad, f"Spanish values in {len(bad)} distributed entries"


# --------------------------------------------------------------------------- #
# the table of compounds and the three files that read or write it             #
# --------------------------------------------------------------------------- #
def _table_lines():
    if not COMPOUND_TABLE.exists():
        pytest.skip("not run from the repository root")
    return COMPOUND_TABLE.read_text(encoding="utf-8").splitlines()


def test_f855_the_compound_table_header_is_english():
    assert tuple(_table_lines()[0].split(",")) == TABLE_HEADER


def test_f855_the_writer_of_the_compound_table_writes_that_header():
    """`import_compounds.py` rewrites this file: if it still wrote the old
    header, a re-import would undo the translation without a word."""
    if not TABLE_WRITER.exists():
        pytest.skip("not run from the repository root")
    src = TABLE_WRITER.read_text(encoding="utf-8")
    m = re.search(r"w\.writerow\(\[(.*?)\]\)", src, re.S)
    assert m, "the header row was not found in the writer"
    written = tuple(x.strip().strip('"') for x in m.group(1).split(","))
    assert written == TABLE_HEADER == tuple(_table_lines()[0].split(","))


def test_f855_the_campaign_scripts_still_find_the_48_compounds():
    """The breakage to avoid: `resp_campaign.sh` skips the header by comparing
    the first field with the column NAME. If the name changes and the script
    does not, the header becomes a 49th compound called `compound`."""
    lines = _table_lines()
    if not TABLE_READER_SH.exists():
        pytest.skip("not run from the repository root")
    sh = TABLE_READER_SH.read_text(encoding="utf-8")
    assert f'= {TABLE_HEADER[0]} ]' in sh, "the shell reader skips another name"
    assert "= compuesto ]" not in sh      # the file name still carries the word

    # what each reader sees: the shell one by name, the Python one by position
    header, rows = lines[0], [x for x in lines[1:] if x.strip()]
    seen_sh = [x.split(",")[0] for x in lines
               if x.strip() and x.split(",")[0] != TABLE_HEADER[0]]
    seen_py = [x.split(",")[0] for x in lines[1:] if x.strip()]
    assert seen_sh == seen_py == [x.split(",")[0] for x in rows]
    assert header.split(",")[0] not in seen_sh
    assert len(seen_sh) == 48

    # the Python one reads by position: the columns must not be reordered
    py = TABLE_READER_PY.read_text(encoding="utf-8")
    assert 'splitlines()[1:]' in py and 'split(",")[0]' in py


@pytest.mark.skipif(not _shipped(), reason="no published ligands")
def test_f855_the_provenance_of_every_shipped_entry_is_complete():
    """What the entry has to carry for somebody to cite it: where it comes
    from, its DOI, its licence, and which part is theirs and which is ours."""
    lib = ParamLibrary()
    for d in _shipped():
        m = lib.find_ligand(d.name).meta
        for field in ("source", "source_url", "source_citation", "source_doi",
                      "source_licence", "compound", "charges_from",
                      "atom_types_from", "frcmod_from"):
            assert m.get(field), f"{d.name} without {field}"
