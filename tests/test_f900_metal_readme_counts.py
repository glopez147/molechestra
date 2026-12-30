"""F900: the metal README said there were three kinds of metal centre.

`molechestra/cofactors/published/metal/README.md` ships inside the package and its
first sentence said it held "**published and freely downloadable** parameters
for the bonded model of **three** kinds of metal centre". Both halves were
stale: `metalsites.PACKAGES` has **seven** packages, and **four** of them (the
[Fe2S2] and [Fe3S4] clusters) are NOT published — they were derived here with
MCPB.py + Psi4 (F260), which the rest of the document says but the header
denied.

Same shape as F894, and the same remedy: **no count is written in the .md as a
number this test trusts**. Every number is read from the code
(`metalsites.PACKAGES`, `metalsites.FES_PACKAGES`) and from the tree, and the
sentences that state it have to be found — if one is reworded away the test
fails instead of passing vacuously.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from molechestra import metalsites

METAL_DIR = Path(metalsites.METAL_DIR)
README = METAL_DIR / "README.md"

#: the number words the header uses, so the prose does not have to carry digits
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10}

#: what the stale header said, word for word. The third one is from the
#: scientific review of F900: `fe4s4-swart` was downloaded freely, but its
#: source (the Manchester database) stopped answering in November 2026 and the
#: same README says so, so the present tense cannot come back either.
STALE = ("three kinds of metal centre",
         "**Published and freely downloadable** parameters",
         "and freely downloadable")


def _text() -> str:
    if not README.exists():                          # pragma: no cover
        pytest.skip("the metal README is not there")
    return README.read_text(encoding="utf-8")


def _dirs() -> list[str]:
    return sorted(p.name for p in METAL_DIR.iterdir() if p.is_dir()) \
        if METAL_DIR.is_dir() else []


def _derived() -> list[str]:
    """The packages derived here: the Fe-S ones, which `metalsites` registers
    from their own `site.json` and which carry a `derivacion` block."""
    return sorted(metalsites.FES_PACKAGES.values())


def _published() -> list[str]:
    return sorted(set(metalsites.PACKAGES) - set(_derived()))


def _said(pattern: str, text: str) -> int:
    m = re.search(pattern, text, re.I)
    assert m, f"the sentence `{pattern}` is no longer in the README"
    word = m.group(1).lower()
    return WORDS.get(word, -1) if not word.isdigit() else int(word)


# --------------------------------------------------------------------------- #
# the catalogue the code has                                                   #
# --------------------------------------------------------------------------- #
def test_f900_the_code_and_the_tree_agree_on_the_packages():
    """The baseline of everything below: whatever the README says has to be
    measured against these two, never against another document."""
    assert sorted(metalsites.PACKAGES) == _dirs()
    assert _derived() == ["fe2s2-ox-mcpb", "fe2s2-red-mcpb",
                          "fe3s4-ox-mcpb", "fe3s4-red-mcpb"]
    assert set(_derived()) <= set(metalsites.PACKAGES)
    assert _published() == ["fe4s4-swart", "hemo-cys-4zf6", "zaff"]


def test_f900_only_the_derived_packages_declare_a_derivation():
    """What makes a package 'derived here' is not the README: it is the
    `derivacion` block `tools/fes_mcpb/make_package.py` writes into its
    `site.json` with the PDB, the chain and the QM of the calculation."""
    with_derivation = sorted(
        d for d in _dirs()
        if (METAL_DIR / d / "site.json").exists()
        and "derivacion" in json.loads(
            (METAL_DIR / d / "site.json").read_text(encoding="utf-8")))
    assert with_derivation == _derived()
    for d in with_derivation:
        s = json.loads((METAL_DIR / d / "site.json").read_text(encoding="utf-8"))
        assert s["derivacion"].get("pdb") and s["derivacion"].get("qm")


# --------------------------------------------------------------------------- #
# what the README says                                                         #
# --------------------------------------------------------------------------- #
def test_f900_the_stale_claim_is_gone():
    text = _text()
    for claim in STALE:
        assert claim not in text, f"the stale claim is back: {claim!r}"


def test_f900_the_header_counts_come_from_the_code():
    text = _text()
    assert _said(r"\*\*(\w+) packages\*\* ship", text) == len(metalsites.PACKAGES)
    assert _said(r"\*\*(\w+) come from outside\*\*", text) == len(_published())
    assert _said(r"\*\*(\w+) are NOT published", text) == len(_derived())
    # and the two halves add up to the whole: no package without a group
    assert len(_published()) + len(_derived()) == len(metalsites.PACKAGES)


def test_f900_the_header_puts_each_package_in_the_right_group():
    """The number alone is not enough: a reader has to be able to tell which
    set is which before citing it."""
    text = _text()
    head = text[:text.index("\n## ")]
    pub = head[head.index("come from outside"):head.index("are NOT published")]
    der = head[head.index("are NOT published"):]
    for name in _published():
        assert f"`{name}/`" in pub, f"{name} is not in the published group"
    for name in _derived():
        assert f"`{name}/`" in der, f"{name} is not in the derived group"
    # no crossing over
    for name in _derived():
        assert f"`{name}/`" not in pub, f"{name} is listed as published"
    for name in _published():
        assert f"`{name}/`" not in der, f"{name} is listed as derived"


def test_f900_every_package_on_disk_is_named_in_the_readme():
    """A package that ships and that its own README does not name is the same
    defect F894 corrected next door: the reader concludes it is not there."""
    dirs = _dirs()
    if not dirs:                                     # pragma: no cover
        pytest.skip("no metal packages")
    text = re.sub(r"```.*?```", "", _text(), flags=re.S)
    named = {t.strip().strip("/") for t in re.findall(r"`([^`\n]+)`", text)}
    # `fe2s2-{ox,red}-mcpb` stands for two of them
    for token in list(named):
        m = re.fullmatch(r"(.*)\{([^{}]*)\}(.*)", token)
        if m:
            named.update(m.group(1) + p.strip() + m.group(3)
                         for p in m.group(2).split(","))
    missing = [d for d in dirs if d not in named]
    assert not missing, f"metal packages the README does not name: {missing}"


def test_f900_the_header_does_not_promise_a_single_origin_for_original():
    """The other half of the same claim: `original/` is "as downloaded" only in
    the published packages. In the derived ones it is what MCPB.py left, and
    every package has one."""
    head = re.sub(r"\s+", " ", _text()[:_text().index("\n## ")])
    assert "as they were downloaded" in head
    assert "what MCPB.py left" in head
    for d in _dirs():
        assert (METAL_DIR / d / "original").is_dir(), f"{d} has no original/"
