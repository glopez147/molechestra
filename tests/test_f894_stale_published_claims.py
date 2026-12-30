"""F894/F895: two stale statements in documentation that is published.

F894. The last section of `molechestra/cofactors/published/README.md` —which ships
inside the package— said that the parameter sets carrying a metal "are not
supported by the pipeline" and listed the Fe4S4 cluster of Szaleniec/Swart
among the ones "not downloaded". Both are false: `molechestra/metalsites.py` builds
bonded metal sites (`--metal-sites`) and `cofactors/published/metal/` holds
seven packages, `fe4s4-swart` among them.

F895. `MANUAL.md` claimed "None of the 50 has guessed parameters" about the
published antimicrobials, of which 48 ship (F238 withdrew two). The number is
not written down here either: it is counted from what is on disk, which is what
stops the documents and the tree from drifting apart again.

F903. The same 50 survived in `CITATION.cff`, which F895 did not look at: the
file a journal and GitHub's "Cite this repository" button read. Its abstract
also called everything it ships "published parameter packages", the blanket
F894, F900 and F901 took out of three other surfaces — four of the metal
packages were derived here with MCPB.py + Psi4 (F260).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

from molechestra import cofactor_aliases, metalsites, paramcache

REPO = Path(__file__).resolve().parent.parent
PUBLISHED_README = Path(metalsites.METAL_DIR).parent / "README.md"
COMPOUND_TABLE = REPO / "tools" / "antimicrobial_library" / "compuestos.csv"
CITATION = REPO / "CITATION.cff"

#: sentences of the manuals that state how many published ligands ship. Each
#: one must be found and must carry the real count: if a sentence is reworded
#: or removed the test fails instead of passing vacuously.
LIGAND_COUNT_SENTENCES = {
    "MANUAL.md": (
        r"### (\d+) antimicrobials that already come parameterised",
        r"molechestra ships \*\*(\d+) ready ligands\*\*",
        r"None of the (\d+) has guessed parameters",
    ),
    "MANUAL_ES.md": (
        r"### (\d+) antimicrobianos que ya vienen parametrizados",
        r"molechestra trae \*\*(\d+) ligandos listos\*\*",
        r"Ninguno de los (\d+) tiene par",
    ),
}

#: what the old text said, word for word
STALE_METAL_CLAIMS = (
    "are not supported by the\npipeline",
    "because there are no metal parameters in the stack",
)


def _shipped_ligands() -> list[Path]:
    d = paramcache.PUBLISHED_LIGANDS
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def _metal_dirs() -> list[str]:
    d = Path(metalsites.METAL_DIR)
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def _expand_braces(token: str) -> list[str]:
    """`fe2s2-{ox,red}-mcpb` -> the two names it stands for."""
    m = re.search(r"\{([^{}]*)\}", token)
    if not m:
        return [token]
    out = []
    for piece in m.group(1).split(","):
        out += _expand_braces(token[:m.start()] + piece.strip() + token[m.end():])
    return out


# --------------------------------------------------------------------------- #
# F895: the count in the manuals is the one on disk                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("doc", sorted(LIGAND_COUNT_SENTENCES))
def test_f895_the_manual_count_matches_the_shipped_entries(doc):
    n = len(_shipped_ligands())
    if not n:
        pytest.skip("no published ligands")
    path = REPO / doc
    if not path.exists():
        pytest.skip("not run from the repository root")
    text = path.read_text(encoding="utf-8")
    for pattern in LIGAND_COUNT_SENTENCES[doc]:
        found = re.findall(pattern, text)
        assert found, f"{doc}: the sentence `{pattern}` is no longer there"
        for said in found:
            assert int(said) == n, (
                f"{doc} says {said} published ligands and {n} ship")


def test_f903_the_citation_file_counts_the_shipped_entries():
    """F903: `CITATION.cff` is the file a journal and GitHub's "Cite this
    repository" read, and its abstract said 50 where F238 left 48. Same remedy
    as F895: the number is not written here, it is counted off disk, and the
    sentence has to be FOUND so that deleting it fails too."""
    n = len(_shipped_ligands())
    if not n or not CITATION.exists():
        pytest.skip("not run from the repository root")
    text = re.sub(r"\s+", " ", CITATION.read_text(encoding="utf-8"))
    found = re.findall(r"(\d+) antimicrobial compounds", text)
    assert found, "CITATION.cff no longer says how many antimicrobials ship"
    for said in found:
        assert int(said) == n, f"CITATION.cff says {said} and {n} ship"


def test_f903_the_citation_abstract_does_not_hand_our_packages_to_the_literature():
    """The other half of F903, which is the F894/F900/F901 criterion applied to
    the same file: the abstract called every parameter package it ships
    "published". Four of the metal ones were derived here with MCPB.py + Psi4
    (F260), so the blanket turned our own RESP charges into a citation."""
    if not CITATION.exists():
        pytest.skip("not run from the repository root")
    text = re.sub(r"\s+", " ", CITATION.read_text(encoding="utf-8"))
    assert "ships published parameter packages" not in text, \
        "the stale blanket is back in the abstract of CITATION.cff"
    assert "further metal-site packages derived" in text, \
        "the abstract no longer says which packages are ours"
    # scientific review: the first fix tipped the other way -- "metal-site
    # packages derived here" read as if ALL seven were ours. Three are not.
    assert "ZAFF and Carvalho-Swart metal sites" in text, \
        "the abstract claims other people's metal packages as ours"


def test_f895_the_compound_table_has_one_row_per_shipped_entry():
    """The other side of the same number: the table the manuals send the reader
    to has to describe exactly what is distributed, key by key."""
    shipped = _shipped_ligands()
    if not shipped or not COMPOUND_TABLE.exists():
        pytest.skip("not run from the repository root")
    with COMPOUND_TABLE.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert sorted(r["key"] for r in rows) == [p.name for p in shipped]


def test_f895_no_shipped_entry_has_guessed_parameters():
    """What the sentence of the manuals asserts: zero `ATTN` lines from
    `parmchk2`. It is checked against the data, not against the prose."""
    if not COMPOUND_TABLE.exists():
        pytest.skip("not run from the repository root")
    with COMPOUND_TABLE.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    guessed = [r["compound"] for r in rows if r["frcmod_attn"].strip() != "0"]
    assert not guessed, f"with guessed parameters: {guessed}"


# --------------------------------------------------------------------------- #
# F894: the published README says what is true about the metals                #
# --------------------------------------------------------------------------- #

def test_f894_the_published_readme_does_not_call_the_metal_sets_unsupported():
    text = PUBLISHED_README.read_text(encoding="utf-8")
    for claim in STALE_METAL_CLAIMS:
        assert claim not in text, f"the stale claim is back: {claim!r}"


def test_f894_fe4s4_is_not_listed_among_the_sets_not_downloaded():
    """`fe4s4-swart/` is in the repository: it cannot be an item of the list of
    what was not downloaded (the section may still name it to say so)."""
    assert "fe4s4-swart" in _metal_dirs()
    text = PUBLISHED_README.read_text(encoding="utf-8")
    start = text.index("## Other sets in the same database, not downloaded")
    section = text[start:text.index("\n## ", start + 1)]
    items = [ln for ln in section.splitlines() if ln.startswith("- ")]
    assert items, "the list of what was not downloaded disappeared"
    for item in items:
        assert "Fe\u2084S\u2084" not in item and "fe4s4" not in item, item


def test_f894_every_metal_package_on_disk_is_named_in_the_published_readme():
    """A package that ships and that the README does not name is the defect
    that was corrected: the reader concludes it is not there."""
    dirs = _metal_dirs()
    if not dirs:
        pytest.skip("no metal packages")
    #: the fenced blocks go first: their ``` would shift the pairing of every
    #: inline code span that follows
    text = re.sub(r"```.*?```", "", PUBLISHED_README.read_text(encoding="utf-8"),
                  flags=re.S)
    named: set[str] = set()
    for token in re.findall(r"`([^`]+)`", text):
        named.update(_expand_braces(token.strip().strip("/")))
    missing = [d for d in dirs if d not in named]
    assert not missing, f"metal packages the README does not name: {missing}"


def test_f894_the_packages_the_readme_names_are_the_ones_the_code_builds():
    """`metalsites.PACKAGES` is the catalogue the stages use. The README must
    not promise a package that is not in it (nor the other way round)."""
    dirs = _metal_dirs()
    if not dirs:
        pytest.skip("no metal packages")
    assert sorted(metalsites.PACKAGES) == dirs


def test_f894_no_species_note_says_a_metal_has_no_route():
    """Where the stale claim really hurt: `molechestra params --cofactor-names`
    prints these notes to the user. The haem's said that `separate` aborts
    because there are no metal parameters, and sent the reader to a Giammona
    set that is not in the tree (scientific review of F894)."""
    for sp in cofactor_aliases.SPECIES:
        note = (sp.note or "")
        assert "there are no metal parameters" not in note, sp.code
        assert "Giammona" not in note, sp.code


def test_f894_the_haem_note_names_the_routes_the_code_has():
    """The replacement is not prose either: the package and the flag it names
    have to be the ones `metalsites` actually offers."""
    note = next(s.note for s in cofactor_aliases.SPECIES if s.code == "HEM")
    assert metalsites.PUBLISHED_HEMES == {(("C",), "fe3-hs"): "hemo-cys-4zf6"}
    assert "--heme-state fe3-hs" in note and "--metal-sites mcpb" in note
    # the package it implies ships
    assert "hemo-cys-4zf6" in _metal_dirs()
