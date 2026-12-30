"""F897: nothing enforced which half of the repository gets published.

The project decided (2026-12-23) that the public version is 100 % English and
that every ``*_ES`` document stays private. That decision lived as prose in
``STATUS.md`` -- "prune the internal folders of the public repo" -- so the only
guard was somebody remembering it the day the repository is created.

``tests/publication_policy.py`` is now the single source of truth of the
boundary. These tests audit it from three sides:

a) nothing internal can reach the **installed package**. The ``package-data``
   of ``pyproject.toml`` uses wide wildcards (``cofactors/published/*/*/*/*``),
   so checking a list of names would miss a file dropped into that tree: what
   is checked is that no tracked file under ``molechestra/`` is internal at all,
   and that no pattern reaches outside the package.
b) no published file **links** to an internal one. ``README.md`` is what PyPI
   shows (it is the ``readme`` of the project, copied verbatim into METADATA),
   and it linked to ``README_ES.md`` and ``MANUAL_ES.md``: two links that go
   to a 404 the moment the Spanish copies stay behind (F899).
c) the internal list is **complete**: no document in Spanish is published
   without being either internal or declared in ``SPANISH_PENDING`` with the
   finding that owns it.

What is actually in the distribution was measured, not assumed: on 2026-12-23
``python -m build`` was run on this tree and its sdist and wheel were listed.
The wheel carries ``molechestra/`` plus the ``package-data``; the sdist carries that
plus ``README.md``, ``LICENSE``, ``pyproject.toml`` and -- by a default of
setuptools nobody wrote down -- every ``tests/test*.py``. No ``*_ES`` document
and no internal folder was in either; what WAS in them is three Spanish
documents of the parameter library (F898).
"""
from __future__ import annotations

import posixpath
import re
from pathlib import Path

import pytest

import publication_policy as policy
from publication_policy import (ROOT, internal_reason, is_internal,
                                language_checked, looks_spanish,
                                spanish_fraction)

PYPROJECT = ROOT / "pyproject.toml"

#: these files name internal paths on purpose, as test data
NOT_AUDITED = frozenset({
    "tests/publication_policy.py",
    "tests/test_f897_publication_boundary.py",
    "tests/test_f914_export_ignore.py",
})


@pytest.fixture(scope="module")
def tracked():
    files = policy.tracked_files()
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list to audit")
    return files


# --------------------------------------------------------------------------
# the rule itself
# --------------------------------------------------------------------------
@pytest.mark.parametrize("rel, expected", [
    ("README.md", False),
    ("README_ES.md", True),
    ("MANUAL_ES.md", True),
    ("PROJECT_ES.md", True),                 # does not exist yet: the rule is
    ("ANALISIS_ES.md", True),                # a suffix, not a list
    ("software_landscape/Informe_v2_ES.docx", True),
    ("informes/membranas/informe.md", True),
    ("tools/acceptance/build_test_data.py", True),
    ("tools/sync/sync_copy.sh", True),
    ("tools/presentation/datos/tabla.txt", True),
    ("tools/validation/freesolv/prepare.sh", False),
    ("tools/README.md", False),
    (".claude/settings.json", True),
    ("CLAUDE.md", True),
    ("STATUS.md", True),
    ("molechestra/cli.py", False),
    ("tests/test_units.py", False),
    ("docs/comparison_proprep.md", False),
    # a name that merely contains the letters, not the suffix
    ("tools/fes_mcpb/f341_pcm_esp.py", False),
    ("tests/fixtures/summary_es_legacy.json", False),
])
def test_f897_is_internal_follows_the_decisions(rel, expected):
    assert is_internal(rel) is expected


def test_f897_every_internal_path_says_why():
    for rel in sorted(policy.INTERNAL_FILES):
        assert internal_reason(rel), rel
    for tree in policy.INTERNAL_TREES:
        assert internal_reason(tree + "x.md"), tree


@pytest.mark.parametrize("text, expected", [
    ("Esta carpeta es la biblioteca de parametros de molechestra, y la lee "
     "ParamLibrary para que el usuario no tenga que repetir el calculo de "
     "cada cofactor con las cargas publicadas en la literatura del area. "
     "Cada paquete trae los archivos tal como se bajaron, y los que usa "
     "molechestra son esos mismos con las correcciones de abajo.",
     True),
    ("This folder is the parameter library of molechestra, read by ParamLibrary "
     "so that a user does not have to repeat the calculation of every "
     "cofactor with the charges published in the literature of the field. "
     "Every package carries the files as they were downloaded, and the ones "
     "molechestra uses are those with the corrections below.",
     False),
    # too short to tell: not flagged
    ("la casa de el", False),
])
def test_f897_looks_spanish_separates_the_two_languages(text, expected):
    assert looks_spanish(text) is expected


# --------------------------------------------------------------------------
# a) the installed package
# --------------------------------------------------------------------------
def test_f897_nothing_internal_is_inside_the_installed_package(tracked):
    """Wildcard-proof: whatever the patterns are, they can only match files
    that are in the tree, and no file of the tree under ``molechestra/`` is
    internal."""
    offenders = {f: internal_reason(f) for f in tracked
                 if f.startswith(policy.INSTALLED) and is_internal(f)}
    assert not offenders, (
        "files that are not published live inside the installed package and "
        f"would be shipped by pip install: {offenders}")


def _package_data_patterns() -> dict[str, list[str]]:
    """The ``[tool.setuptools.package-data]`` table. Parsed with a regex and
    not with tomllib because the suite runs on Python 3.10, which has none;
    if the table cannot be found the test fails instead of passing empty."""
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(r"(?ms)^\[tool\.setuptools\.package-data\][ \t]*$\s*(.*?)"
                  r"(?=^\[|\Z)", text)
    assert m, "the package-data table of pyproject.toml was not found"
    out = {}
    for pkg, lst in re.findall(r"(?ms)^([A-Za-z0-9_.\"'-]+)[ \t]*=[ \t]*\[(.*?)\]",
                               m.group(1)):
        out[pkg.strip("\"'")] = re.findall(r"[\"']([^\"']+)[\"']", lst)
    assert out, "the package-data table was found but has no pattern"
    return out


def test_f897_no_package_data_pattern_reaches_outside_its_package():
    """A pattern such as ``../STATUS.md`` would ship an internal document
    without anything else changing."""
    for pkg, patterns in _package_data_patterns().items():
        for pat in patterns:
            assert ".." not in pat, f"{pkg}: {pat} climbs out of the package"
            assert not pat.startswith("/"), f"{pkg}: {pat} is absolute"


def test_f897_what_the_package_data_patterns_match_today_is_public():
    """The patterns expanded over the real tree: this is what a wheel built
    from this checkout carries."""
    offenders = {}
    for pkg, patterns in _package_data_patterns().items():
        base = ROOT / Path(pkg.replace(".", "/"))
        if not base.is_dir():
            pytest.skip(f"the package {pkg} is not in this checkout")
        for pat in patterns:
            for hit in base.glob(pat):
                if not hit.is_file():
                    continue
                rel = hit.relative_to(ROOT).as_posix()
                if is_internal(rel):
                    offenders[rel] = f"{pkg}: {pat}"
    assert not offenders, (
        f"the package-data patterns ship internal files: {offenders}")


def test_f897_the_readme_pypi_shows_is_the_published_one():
    """``readme`` is copied verbatim into the distribution's METADATA, which
    is the page PyPI renders."""
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(r"(?m)^readme\s*=\s*[\"']([^\"']+)[\"']", text)
    assert m, "pyproject.toml declares no readme"
    assert not is_internal(m.group(1)), \
        f"the readme of the distribution is an internal document: {m.group(1)}"


def test_f897_the_tests_setuptools_adds_to_the_sdist_are_public(tracked):
    """Measured on 2026-12-23: setuptools puts every ``tests/test*.py`` into
    the sdist on its own, with no MANIFEST.in and nothing in pyproject asking
    for it. Whatever is named like that is published."""
    offenders = [f for f in tracked
                 if re.fullmatch(r"tests?/test[^/]*\.py", f) and is_internal(f)]
    assert not offenders, (
        f"setuptools would put these internal files in the sdist: {offenders}")


# --------------------------------------------------------------------------
# b) links that break at publication
# --------------------------------------------------------------------------
MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


#: files that read a ``*_ES`` document and already tolerate its absence, which
#: is why the check below looks at the internal TREES and not at that suffix:
#: ``tests/test_f492_seed_texts.py`` skips a text that is not in the checkout
#: (taught to on 2026-12-09) and ``tools/manual_docx/gen_manual.js`` only names
#: it in a comment, to choose the title of the table of contents.
CODE_SUFFIXES = (".py", ".sh", ".js", ".yml", ".yaml", ".toml", ".cfg")


def test_f897_no_published_script_needs_a_file_from_an_internal_tree(tracked):
    """A published test that loads a script by path from a folder that stays
    behind cannot run in the public repository. Fourteen tests load scripts
    from ``tools/`` by path, and three of its folders are internal."""
    offenders = {}
    for rel in tracked:
        if rel in NOT_AUDITED or is_internal(rel):
            continue
        if not rel.endswith(CODE_SUFFIXES):
            continue
        text = policy.read_text(rel)
        if text is None:
            continue
        for tree in policy.INTERNAL_TREES:
            for m in re.finditer(re.escape(tree) + r"[A-Za-z0-9_./-]*", text):
                offenders.setdefault(rel, set()).add(m.group(0))
    assert not offenders, (
        "published code names a path inside an internal tree; it breaks the "
        f"day that tree stays behind: { {k: sorted(v) for k, v in offenders.items()} }")


FENCE = re.compile(r"^\s*(```|~~~)")


def internal_links(text: str, here: Path) -> list[str]:
    """Markdown links of ``text`` that land on an internal path, as
    ``<line>: <link>``. A fenced code block is NOT scanned: what is inside one
    is quoted text and not a link, and ``ANALISIS.md`` quotes the three broken
    links of F899 verbatim."""
    found, fenced = [], False
    for n, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        for m in MD_LINK.finditer(line):
            target = m.group(1).split("#")[0].strip()
            if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target):
                continue               # http:, https:, mailto:, ftp:
            if is_internal(posixpath.normpath((here / target).as_posix())):
                found.append(f"{n}: {m.group(0)}")
    return found


@pytest.mark.parametrize("text, expected", [
    ("see [the manual](MANUAL_ES.md) for more", 1),
    ("see [the manual](MANUAL.md) for more", 0),
    ("```\n[`MANUAL_ES.md`](MANUAL_ES.md)\n```\n", 0),
    ("```\nquoted\n```\nand [here](../STATUS.md)", 1),
    ("[a](https://example.com/MANUAL_ES.md)", 0),
    ("[a](../CLAUDE.md)", 1),
])
def test_f897_internal_links_skips_quoted_text(text, expected):
    assert len(internal_links(text, Path("docs"))) == expected


def test_f897_no_published_document_links_to_an_internal_one(tracked):
    offenders = {}
    for rel in tracked:
        if rel in NOT_AUDITED or is_internal(rel) or not rel.endswith(".md"):
            continue
        text = policy.read_text(rel)
        if text is None:
            continue
        hits = internal_links(text, Path(rel).parent)
        if hits:
            offenders[rel] = hits
    assert not offenders, (
        "published documents link to files that stay in the private "
        f"repository; the link is a 404 the day it is published: {offenders}")


# --------------------------------------------------------------------------
# c) the internal list is complete
# --------------------------------------------------------------------------
def test_f897_every_spanish_document_is_internal_or_declared(tracked):
    offenders = {}
    for rel in tracked:
        if rel in NOT_AUDITED or not language_checked(rel):
            continue
        if rel in policy.SPANISH_PENDING:
            continue
        text = policy.read_text(rel)
        if text is None or not looks_spanish(text):
            continue
        offenders[rel] = round(spanish_fraction(text), 4)
    assert not offenders, (
        "published files are in Spanish and are neither internal nor declared "
        f"in SPANISH_PENDING: {offenders}. Translate it, add it to "
        "INTERNAL_FILES / INTERNAL_TREES, or declare it with its finding.")


def test_f897_a_declared_file_that_was_translated_leaves_the_list():
    """A list of exceptions that nothing shrinks is a list that grows. An
    entry that is no longer Spanish fails here until it is removed."""
    stale = {}
    for rel, reason in policy.SPANISH_PENDING.items():
        text = policy.read_text(rel)
        if text is None:
            continue                   # already pruned, or not in this tree
        if not looks_spanish(text):
            stale[rel] = reason
    assert not stale, (
        "these files are declared as pending translation and are already in "
        f"English: take them off SPANISH_PENDING: {sorted(stale)}")


def test_f897_every_declared_file_is_a_published_one():
    """An internal file has no business on the list of published files that
    are still in Spanish: it is allowed to be in Spanish forever."""
    wrong = {rel: internal_reason(rel) for rel in policy.SPANISH_PENDING
             if is_internal(rel)}
    assert not wrong, f"internal files declared as pending translation: {wrong}"


def test_f897_every_declared_file_names_its_finding():
    missing = [rel for rel, why in policy.SPANISH_PENDING.items()
               if not re.search(r"\bF\d{2,4}\b", why)]
    assert not missing, (
        f"declared without the finding that owns them: {missing}")


# --------------------------------------------------------------------------
# the boundary against the tree
# --------------------------------------------------------------------------
def test_f897_the_internal_entries_are_real_paths(tracked):
    """Either this is the private checkout, and every internal entry is in it,
    or it is the published one, and none is: a half-pruned tree, or an entry
    that was renamed and forgotten, is caught here."""
    internal = [f for f in tracked if is_internal(f)]
    if not internal:
        pytest.skip("the published tree: nothing internal left to check")
    missing = [f for f in policy.INTERNAL_FILES if not (ROOT / f).exists()]
    assert not missing, (
        f"declared internal but not in the tree (renamed? deleted?): {missing}")
    empty = [t for t in policy.INTERNAL_TREES
             if not any(f.startswith(t) for f in internal)]
    assert not empty, f"internal trees with no file in them: {empty}"
