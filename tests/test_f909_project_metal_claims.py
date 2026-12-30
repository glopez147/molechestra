"""F909: the defects F901 corrected in the manuals, the READMEs and the CLI,
still standing in `PROJECT.md`, which F901 left alone on purpose (another agent
held the file) and which goes to the public repository (F906).

* §5.20 said a metal is built bonded when it matches a "published and freely
  downloadable" package - the two halves the scientific review of F900
  rejected - and named only three of the seven packages that ship. The four
  [Fe2S2]/[Fe3S4] ones are OURS (MCPB.py + Psi4, F260), and its Flags line
  named neither `mcpb` nor `--fes-state`, the flag that reaches them.
* the module map (§3) repeated the `metalsites.py` line F901 fixed in both
  READMEs, said the whole of `cofactors/published/` was "parameters from the
  LITERATURE" (its `residues/` and four of its `metal/` packages are computed
  here), and named two test files that were renamed into English.
* §5.20 was cited as "(published packages)" from §5.6, and §5.27 called the
  P450 haem a "Published package": it is the model of the MCPB.py tutorial and
  has no parameters paper of its own.
* §5.29 and §12.21 called F194 "open" after it was closed, on 2026-12-23, as a
  declared limit of the external engine.

No count is written here as a digit to be trusted: every one is read from
`metalsites.PACKAGES` / `metalsites.FES_PACKAGES`, and every sentence that
states one has to be FOUND, so that rewording it away fails the test instead of
passing it vacuously (the pattern of F894/F900/F901). `PROJECT_ES.md` is frozen
(F890) and private (F897): it is not read here.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from molechestra import metalsites

REPO = Path(__file__).resolve().parent.parent

#: number words the prose uses, so the document carries no digits
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10}

#: programs of AmberTools that the map names and that are not ours
EXTERNAL_PY = {"MCPB.py", "MMPBSA.py"}


def _project() -> str:
    path = REPO / "PROJECT.md"
    if not path.exists():                              # pragma: no cover
        pytest.skip("PROJECT.md is not in the checkout")
    return path.read_text(encoding="utf-8")


def _section(title_start: str, next_start: str) -> str:
    text = _project()
    a = text.index(title_start)
    b = text.index(next_start, a + 1)
    return text[a:b]


def _s520() -> str:
    return _section("### 5.20 ", "\n### ")


def _module_map() -> str:
    return _section("## 3. Module map", "\n## 4. ")


def _derived() -> list[str]:
    return sorted(metalsites.FES_PACKAGES.values())


def _from_outside() -> list[str]:
    return sorted(set(metalsites.PACKAGES) - set(_derived()))


def _said(pattern: str, text: str, where: str) -> int:
    m = re.search(pattern, re.sub(r"\s+", " ", text), re.I)
    assert m, f"{where}: the sentence `{pattern}` is no longer there"
    word = m.group(1).lower()
    return int(word) if word.isdigit() else WORDS.get(word, -1)


# --------------------------------------------------------------------------- #
# §5.20                                                                        #
# --------------------------------------------------------------------------- #
def test_f909_s520_does_not_call_the_packages_published_and_downloadable():
    flat = re.sub(r"\s+", " ", _s520())
    assert "published and freely downloadable" not in flat
    assert "freely downloadable" not in flat, \
        "present tense the review of F900 rejected: a source stopped answering"


def test_f909_s520_counts_come_from_the_code():
    """Add a package, or publish one of ours, and this fails until §5.20 is
    rewritten. The three numbers are read from `metalsites`."""
    text, where = _s520(), "PROJECT.md §5.20"
    assert _said(r"one of the (\w+) parameter packages that ship", text,
                 where) == len(metalsites.PACKAGES)
    assert _said(r"(\w+) of them taken from outside", text, where) \
        == len(_from_outside())
    assert _said(r"(\w+) derived here with MCPB\.py", text, where) \
        == len(_derived())


def test_f909_s520_names_the_derived_clusters_and_their_section():
    flat = re.sub(r"\s+", " ", _s520())
    assert "[Fe2S2]" in flat and "[Fe3S4]" in flat
    assert "F260" in flat and "§5.33" in flat


def test_f909_s520_flags_line_names_the_routes_to_every_package():
    m = re.search(r"^Flags:(.+?)(?:\n\n)", _s520(), re.M | re.S)
    assert m, "PROJECT.md §5.20: the Flags line is no longer there"
    flags = re.sub(r"\s+", " ", m.group(1))
    assert "mcpb" in flags, "the Flags line does not name --metal-sites mcpb"
    assert "--fes-state" in flags, \
        "the Flags line does not name the flag that reaches the derived packages"


# --------------------------------------------------------------------------- #
# the rest of the document                                                     #
# --------------------------------------------------------------------------- #
def test_f909_module_map_metalsites_line_is_the_readme_one():
    m = re.search(r"^\S*\s*metalsites\.py\s+(.+)$", _module_map(), re.M)
    assert m, "the module map no longer names metalsites.py"
    line = m.group(1)
    assert "published" not in line.lower(), line
    assert "taken from outside" in line and "derived here" in line, line


def test_f909_module_map_does_not_hand_the_published_tree_to_the_literature():
    """`cofactors/published/` also holds `residues/` (computed by molechestra) and
    four metal packages derived here."""
    flat = re.sub(r"\s+", " ", _module_map())
    stale = "parameters from the LITERATURE" in flat
    assert not stale, "the map still calls the whole tree literature"
    tail = flat.split("published/", 1)[1][:500]
    assert "derived here" in tail
    assert _said(r"(\w+) of metal/\),", tail, "the map") == len(_from_outside())
    assert _said(r"(\w+) of metal/, §5\.20", tail, "the map") == len(_derived())


def test_f909_the_cross_reference_to_s520_does_not_say_published():
    # booleans first: pytest's explanation of `in` over the whole document
    # diffs ~7000 lines and takes minutes
    flat = re.sub(r"\s+", " ", _project())
    stale = "§5.20 (published packages)" in flat
    assert not stale, "§5.6 still cites §5.20 as published packages"
    assert re.search(r"§5\.20 \(packages taken from outside and derived here\)",
                     flat), "the cross-reference of --keep-ions to §5.20 is gone"


def test_f909_the_p450_heme_is_not_called_a_published_package():
    flat = re.sub(r"\s+", " ", _section("### 5.27 Automatic", "\n### "))
    stale = "**Published package**" in flat
    assert not stale, "§5.27 still calls the P450 haem a published package"
    assert "no parameters paper of its own" in flat


def test_f909_every_py_named_in_the_module_map_is_in_the_tree():
    """`enlaces.py`, `geometria.py` and `agua.py` were there until F906; the
    same sweep found `test_geometria` and `test_campania`. A name in the map is
    a path, and it has to resolve."""
    try:
        files = subprocess.run(["git", "ls-files"], cwd=REPO, check=True,
                               capture_output=True, text=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):   # pragma: no cover
        pytest.skip("not a git checkout")
    basenames = {f.rsplit("/", 1)[-1] for f in files}
    text = _module_map()
    named = set(re.findall(r"\b([A-Za-z0-9_]+\.py)\b", text)) - EXTERNAL_PY
    missing = sorted(n for n in named if n not in basenames)
    assert not missing, f"the module map names files that do not exist: {missing}"
    tests = set(re.findall(r"\b(test_[a-z0-9_]+)\b", text))
    missing = sorted(t for t in tests if f"{t}.py" not in basenames)
    assert not missing, f"the module map names tests that do not exist: {missing}"


# --------------------------------------------------------------------------- #
# F194                                                                         #
# --------------------------------------------------------------------------- #
def test_f909_f194_is_not_called_open_once_closed():
    """The status is read from ANALISIS.md, not assumed: if F194 reopens, the
    second assertion stops applying and the first one says so."""
    analisis = (REPO / "ANALISIS.md").read_text(encoding="utf-8")
    head = re.search(r"^### F194\..*$", analisis, re.M)
    assert head, "ANALISIS.md has no F194 entry"
    if "DECLARED" not in head.group(0):                # pragma: no cover
        pytest.skip("F194 is no longer a declared limit: re-read PROJECT.md")
    flat = re.sub(r"\s+", " ", _project())
    still_open = bool(re.search(r"F194 \(`CL_OUT_OF_HOST_MEMORY`, open", flat))
    assert not still_open, "PROJECT.md still calls F194 open"
    mentions = re.findall(
        r"F194 \(`CL_OUT_OF_HOST_MEMORY`, declared limit of the external engine",
        flat)
    assert len(mentions) == 2, \
        "§5.29 and §12.21 have to say F194 is a declared limit"


# --------------------------------------------------------------------------- #
# what F909 left out of its scope: README.md and the help of --heme-state      #
# --------------------------------------------------------------------------- #
def _readme() -> str:
    path = REPO / "README.md"
    if not path.exists():                              # pragma: no cover
        pytest.skip("README.md is not in the checkout")
    return path.read_text(encoding="utf-8")


def _readme_section(title_start: str, next_start: str) -> str:
    text = _readme()
    a = text.index(title_start)
    return text[a:text.index(next_start, a + 1)]


def test_f909_readme_metal_paragraphs_do_not_call_the_packages_published():
    """§4.4 sent every bonded site to "a published package" and named only the
    two packages that need no state flag; the P450 haem has no parameters
    paper and the Fe-S ones are ours (F260)."""
    flat = re.sub(r"\s+", " ", _readme_section("### 4.4 ", "\n## 4.5 "))
    assert "published package" not in flat
    assert "--fes-state" in flat and "--heme-state fe3-hs" in flat, \
        "§4.4 no longer names the flags that reach the other packages"
    assert "derived here" in flat and "taken from outside" in flat


def test_f909_readme_s64_does_not_hand_the_published_tree_to_the_literature():
    flat = re.sub(r"\s+", " ", _readme_section("## 6.4 ", "\n### 6.5 "))
    lead = flat.split("```", 1)[0]
    assert "taken from the literature, usable" not in lead
    assert "taken from outside" in lead and "derived here" in lead
    assert "residues/" in lead and "metal/" in lead


def test_f909_readme_module_map_does_not_call_published_literature():
    m = re.search(r"published/ \(([^)]*)\)",
                  re.sub(r"\s*#\s*", " ", _readme()))
    assert m, "the module map of README.md no longer describes published/"
    assert "LITERATURE" not in m.group(1)
    assert "taken from outside" in m.group(1) and "derived here" in m.group(1)


def test_f909_heme_state_help_does_not_say_published():
    """The help is read from the parser, which is what the user sees."""
    import argparse

    from molechestra import cli

    found: set[str] = set()

    def walk(parser):
        for action in parser._actions:
            if "--heme-state" in (action.option_strings or []):
                found.add(action.help or "")
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    walk(sub)

    walk(cli.build_parser())
    assert len(found) == 1, f"--heme-state has {len(found)} helps"
    text = re.sub(r"\s+", " ", found.pop())
    assert "published" not in text.lower(), text
    assert "taken from outside" in text and "MCPB.py tutorial" in text, text
