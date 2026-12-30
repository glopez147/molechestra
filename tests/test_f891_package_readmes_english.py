"""F891: the documentation that ships INSIDE the package was in Spanish.

`package-data` of `pyproject.toml` copies `cofactors/**` into the installed
package, so `cofactors/README.md`, `cofactors/published/metal/README.md`,
`cofactors/published/residues/README.md`, the header comments of
`cofactors/nadph.map`, the `note` of `cofactors/nadph.json`, the two deliberate
placeholders (`nadph.prep`, `nadph.frcmod`) and the title line of
`HEMO_4ZF6.frcmod` are read by whoever downloads molechestra. They were in Spanish
while the public version is 100 % English. This continues F855, which did
`published/README.md` and the `meta.json` of the 48 ligands.

It is a TRANSLATION: the test pins both sides, that no Spanish is left and that
nothing the files DECLARE changed (the atom map, the parameter lines of the
frcmod, the `PLACEHOLDER` marker the tleap guard looks for).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COF = ROOT / "molechestra" / "cofactors"

#: the shipped text files this entry translated
SHIPPED_TEXT = (
    COF / "README.md",
    COF / "published" / "README.md",          # F855
    COF / "published" / "metal" / "README.md",
    COF / "published" / "residues" / "README.md",
    COF / "nadph.map",
    COF / "nadph.prep",
    COF / "nadph.frcmod",
    COF / "published" / "metal" / "hemo-cys-4zf6" / "HEMO_4ZF6.frcmod",
)

#: words that only occur in Spanish and that these files used. Accented author
#: names (Rappé, Füsti-Molnár, Martí, Gelpí) are NOT Spanish text and stay.
SPANISH_WORDS = (
    "para", "con", "que", "los", "las", "del", "una", "por", "sin", "como",
    "este", "esta", "solo", "hay", "archivo", "archivos", "cargas", "enlace",
    "residuo", "residuos", "atomos", "cada", "desde", "segun", "aqui",
    "donde", "cuando", "parametros", "paquete", "carpeta", "nombre",
    "nombres", "mapa", "pesados", "reales", "plantilla", "biblioteca",
    "ligandos", "cofactores", "aminoacidos", "sitios", "metalicos",
    "publicados", "tutorial de", "hemo", "espin", "renombrados", "valores",
    "tipos", "faltantes", "secciones", "esperadas", "vacias", "proposito",
    "usuario", "inventados", "ensamblado", "formato", "identidad",
    "nicotinamida", "pirofosfato", "adenina", "ribosa", "fosfato",
    "obsoleto", "verificado", "reemplazar", "debe", "cubrir", "estan",
)


def _prose(text: str) -> str:
    """The text without what is NOT prose: fenced blocks and inline code.
    A path, a flag, a unit name or a key of the library is an identifier and is
    not translated (`hemo-cys-4zf6/`, `correccion_carga`, `tipo-I`)."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return re.sub(r"`[^`]*`", " ", text, flags=re.S)


def _spanish_in(text: str) -> list[str]:
    low = _prose(text).lower()
    return sorted({w for w in SPANISH_WORDS
                   if re.search(rf"\b{re.escape(w)}\b", low)})


def _read(p: Path) -> str:
    if not p.exists():                               # pragma: no cover
        pytest.skip(f"{p.name} is not there")
    return p.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", SHIPPED_TEXT, ids=lambda p: p.name)
def test_f891_no_shipped_document_is_in_spanish(path):
    found = _spanish_in(_read(path))
    assert not found, f"{path.relative_to(ROOT)}: Spanish words {found}"


def test_f891_the_note_of_the_nadph_sidecar_is_english():
    meta = json.loads(_read(COF / "nadph.json"))
    assert not _spanish_in(meta["note"]), meta["note"]
    # it still says the three things that matter
    assert "nadph-ryde" in meta["note"]
    assert "PLACEHOLDER" in meta["note"]
    assert meta["lib_resname"] == "NPH" and meta["charge"] == -4
    assert meta["reactive"] == "C4N"


def test_f891_the_atom_map_still_maps_the_same_48_atoms():
    """Only the comments were translated. The data lines are what `assemble`
    reads, and the translation must not have touched one name."""
    pairs = []
    for line in _read(COF / "nadph.map").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        assert len(toks) % 2 == 0, line
        pairs += [(toks[i], toks[i + 1]) for i in range(0, len(toks), 2)]
    assert len(pairs) == 48                           # spec §8.3
    assert ("C4N", "C4N") in pairs                    # the reactive atom
    assert ("C'N1", "C1D") in pairs and ("P'A2", "P2B") in pairs
    assert len({p[0] for p in pairs}) == 48           # no prep name repeated


def test_f891_the_placeholders_still_say_PLACEHOLDER():
    """The trap to avoid: `s09_tleap._reject_placeholder` and
    `toolchain._find_data_file` look for the literal `PLACEHOLDER` in the first
    4000 characters. Translating the surrounding prose must not remove it, or
    tleap would run with parameters that are not real."""
    from molechestra import toolchain
    from molechestra.errors import PreflightError
    from molechestra.s09_tleap import _reject_placeholder
    for name in ("nadph.prep", "nadph.frcmod"):
        p = COF / name
        head = _read(p)[:4000]
        assert "PLACEHOLDER" in head.upper()
        with pytest.raises(PreflightError, match="(?i)placeholder"):
            _reject_placeholder(p)
        assert "PLACEHOLDER" in (toolchain._find_data_file(name, None) or "")


def test_f891_the_frcmod_of_the_haem_only_changed_its_title_line():
    """`HEMO_4ZF6.frcmod` carries the numbers of the official prmtop of the
    tutorial: only line 1 is prose."""
    lines = _read(COF / "published" / "metal" / "hemo-cys-4zf6"
                  / "HEMO_4ZF6.frcmod").splitlines()
    assert "4ZF6_solv.prmtop" in lines[0] and "MCPB.py" in lines[0]
    assert lines[1] == "MASS"
    assert "M1" in lines[2] and "55.8500" in lines[2]
    for sec in ("BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON"):
        assert sec in lines, sec


def test_f891_the_writer_of_that_frcmod_writes_the_same_title():
    """The trap of F855: re-running the converter would undo the translation
    without a word. The two were changed in the same commit."""
    src = ROOT / "tools" / "heme_metal" / "convert_4zf6.py"
    if not src.exists():                             # pragma: no cover
        pytest.skip("not run from the repository root")
    txt = src.read_text(encoding="utf-8")
    title = _read(COF / "published" / "metal" / "hemo-cys-4zf6"
                  / "HEMO_4ZF6.frcmod").splitlines()[0]
    # the writer breaks it over three string literals: compare word by word
    written = " ".join(re.findall(r'"([^"]*)"',
                                  re.search(r"out = \[(.*?), \"MASS\"\]", txt,
                                            re.S).group(1)))
    assert written.split() == title.split()


def test_f891_no_number_or_citation_of_the_metal_readme_changed():
    """Translation, not editing: the biggest of the three READMEs keeps its
    DOIs, its PDB codes and its tables."""
    txt = _read(COF / "published" / "metal" / "README.md")
    for doi in ("10.1021/ci400718m", "10.1021/ct1002626",
                "10.1021/acs.jcim.5b00674", "10.1021/bi00461a009",
                "10.1021/bi983008i", "10.1063/1.5027379",
                "10.5281/zenodo.4742814"):
        assert doi in txt, doi
    for pdb in ("1CZP", "7FD1", "6FDR", "1A70", "2FDN", "2GIV", "3KS3",
                "4ZF6", "1DZ8", "1HRC", "2CTH", "1ZOY"):
        assert pdb in txt, pdb
    assert len([l for l in txt.splitlines() if l.lstrip().startswith("|")]) == 107
    assert len([l for l in txt.splitlines() if l.startswith("#")]) == 9
