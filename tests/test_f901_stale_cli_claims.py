"""F901/F902: the `--help` of two `separate` flags described the metal packages
as the tree looked before F260.

F901. `--metal-sites` opened with "BONDED metal sites with **published**
parameters" and then named three: the Fe4S4 of Carvalho/Swart, the ZAFF Zn and
the P450 haem. Seven packages ship (`metalsites.PACKAGES`) and **four of them
are not published**: [Fe2S2] and [Fe3S4], ox and red, were derived here with
MCPB.py + Psi4 (F260). This is the defect F894 and F900 closed in two READMEs,
in the surface a user reads first and the one a methods section is written
from: somebody who cited `--help` would have attributed our own RESP charges to
the literature. The same sentence was repeated in the module map of
`README.md`/`README_ES.md`, in the flag table of `MANUAL.md`/`MANUAL_ES.md` and
in the opening line of `metalsites.py`, whose own body says the opposite twenty
lines further down. `--fes-state`, right below it in the same parser, already
said "derived with MCPB.py + Psi4": the two helps of one file disagreed.

F902. `--keep-ions` said the Fe-S clusters and the prosthetic groups "need
MCPB.py". True when it was written, stale since F260: an FES or an F3S is built
from the package that ships, with `--fes-state ox|red` and no QM at all, and a
P450 haem with a Cys axis comes from `hemo-cys-4zf6` with `--heme-state
fe3-hs`. The flag sent the reader to hours of quantum chemistry that the
pipeline does not run for those centres.

No count below is written in this file as a digit to be trusted: every one is
read from `metalsites.PACKAGES` and `metalsites.FES_PACKAGES`, and every
sentence that states one has to be FOUND, so that rewording it away fails the
test instead of passing it vacuously. That is the pattern of F894 and F900.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from molechestra import cli, metalsites

REPO = Path(__file__).resolve().parent.parent
METAL_DIR = Path(metalsites.METAL_DIR)

#: the number words the prose uses, so no document has to carry digits. The
#: `_ES` copies are read with the same reader, so their words are here too
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
         "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10}

#: what the two helps said, word for word
STALE_METAL_SITES = "BONDED metal sites with published parameters"
STALE_KEEP_IONS = "those need MCPB.py"

#: the documents that repeated the `--metal-sites` sentence, and the line of
#: each one that has to be there and has to be right
MIRRORS = {
    "MANUAL.md": r"\|\s*`--metal-sites \{auto,mcpb,off\}`\s*\|(.+?)\|\s*$",
    "MANUAL_ES.md": r"\|\s*`--metal-sites \{auto,mcpb,off\}`\s*\|(.+?)\|\s*$",
    "README.md": r"^\s*metalsites\.py\s+#(.+)$",
    "README_ES.md": r"^\s*metalsites\.py\s+#(.+)$",
}


def _help(flag: str) -> str:
    """The help of `flag`, wherever in the subcommands it was declared. It is
    one string: the flag comes from a shared parent parser."""
    found: set[str] = set()

    def walk(parser):
        for action in parser._actions:
            if flag in (action.option_strings or []):
                found.add(action.help or "")
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    walk(sub)

    walk(cli.build_parser())
    assert found, f"{flag} is no longer in the parser"
    assert len(found) == 1, f"{flag} has {len(found)} different helps"
    return re.sub(r"\s+", " ", found.pop())


def _derived() -> list[str]:
    """The packages derived here: the Fe-S ones (F260, F900)."""
    return sorted(metalsites.FES_PACKAGES.values())


def _from_outside() -> list[str]:
    """Not "published": of these three only `fe4s4-swart` and `zaff` have a
    parameters paper of their own. `hemo-cys-4zf6` is the model of the official
    MCPB.py tutorial and the paper its table cites is the one of the METHOD
    (scientific review of F900), so the documents say "taken from outside"."""
    return sorted(set(metalsites.PACKAGES) - set(_derived()))


def _said(pattern: str, text: str, where: str) -> int:
    m = re.search(pattern, text, re.I)
    assert m, f"{where}: the sentence `{pattern}` is no longer there"
    word = m.group(1).lower()
    return int(word) if word.isdigit() else WORDS.get(word, -1)


def _doc(name: str) -> str:
    path = REPO / name
    if not path.exists():                              # pragma: no cover
        pytest.skip(f"{name} is not in the checkout")
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# the catalogue, measured. Everything below is compared against this           #
# --------------------------------------------------------------------------- #
def test_f901_the_code_and_the_tree_agree_on_the_packages():
    on_disk = sorted(p.name for p in METAL_DIR.iterdir() if p.is_dir())
    assert sorted(metalsites.PACKAGES) == on_disk
    assert _derived() == ["fe2s2-ox-mcpb", "fe2s2-red-mcpb",
                          "fe3s4-ox-mcpb", "fe3s4-red-mcpb"]
    assert _from_outside() == ["fe4s4-swart", "hemo-cys-4zf6", "zaff"]


# --------------------------------------------------------------------------- #
# F901: the --help of --metal-sites                                            #
# --------------------------------------------------------------------------- #
def test_f901_the_metal_sites_help_does_not_call_every_package_published():
    assert STALE_METAL_SITES not in _help("--metal-sites"), \
        "the stale claim is back in the help of --metal-sites"


def test_f901_the_metal_sites_help_counts_come_from_the_code():
    """Add a package, or publish one of ours, and this fails until the help is
    updated. The three numbers are read from `metalsites`, never from prose."""
    text = _help("--metal-sites")
    where = "--metal-sites"
    assert _said(r"the (\w+) parameter packages that ship", text, where) \
        == len(metalsites.PACKAGES)
    assert _said(r"(\w+) of them taken from outside", text, where) \
        == len(_from_outside())
    assert _said(r"(\w+) derived here with MCPB\.py", text, where) \
        == len(_derived())


def test_f901_the_metal_sites_help_names_the_route_to_the_derived_packages():
    """The four that are ours are reached with `--fes-state`, which the old
    help did not mention at all: the user could not tell they existed."""
    text = _help("--metal-sites")
    assert "--fes-state" in text
    assert "--heme-state fe3-hs" in text


def test_f901_the_two_helps_of_the_same_file_agree():
    """`--fes-state` was already right ("parameters derived with MCPB.py +
    Psi4"). The defect was that `--metal-sites`, eighty lines above it in the
    same parser, called the same four packages published."""
    assert "derived with MCPB.py + Psi4" in _help("--fes-state")
    assert "published" not in _help("--metal-sites").lower()
    assert "taken from outside" in _help("--metal-sites")


# --------------------------------------------------------------------------- #
# F901: the documents that repeated it                                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("doc", sorted(MIRRORS))
def test_f901_the_mirror_of_the_sentence_is_there_and_is_right(doc):
    """Each document has ONE line about `metalsites`. It has to be found (so
    deleting it fails too) and it must not hand the four derived packages to
    the literature."""
    m = re.search(MIRRORS[doc], _doc(doc), re.M)
    assert m, f"{doc}: the line about metalsites is no longer there"
    line = m.group(1)
    for stale in ("published parameters (Fe4S4, ZAFF)",
                  "parámetros publicados (Fe4S4, ZAFF)",
                  "parametros publicados (Fe4S4, ZAFF)"):
        assert stale not in line, \
            f"{doc}: the stale claim is back: {line.strip()}"


@pytest.mark.parametrize("doc", ["MANUAL.md", "MANUAL_ES.md"])
def test_f901_the_manual_row_counts_come_from_the_code(doc):
    """The two flag tables state the split, so they carry the same two numbers
    the help does and they are read from the same place."""
    m = re.search(MIRRORS[doc], _doc(doc), re.M)
    assert m, f"{doc}: the --metal-sites row is no longer there"
    row = m.group(1)
    lit = r"(\w+) (?:taken from outside|de afuera)"
    der = r"(\w+) (?:derived here|derivados acá|derivados aca)"
    assert _said(lit, row, doc) == len(_from_outside())
    assert _said(der, row, doc) == len(_derived())


#: §7.3 of each manual opens the bonded model with a heading, and under it a
#: table whose third row already said the Fe-S packages are derived here. The
#: heading said "published parameters": the header denied its own table, which
#: is the shape F900 closed in the metal README.
BONDED_HEADING = {
    "MANUAL.md": (r"^##### The bonded model, with (.+)$",
                  r"(\w+) of them come\s+from outside",
                  r"(\w+) were derived here with MCPB\.py"),
    "MANUAL_ES.md": (r"^##### El modelo enlazado, con (.+)$",
                     r"(\w+)\s+vienen de afuera",
                     r"(\w+) se derivaron acá"),
}


@pytest.mark.parametrize("doc", sorted(BONDED_HEADING))
def test_f901_the_bonded_model_heading_does_not_deny_its_own_table(doc):
    head, lit, der = BONDED_HEADING[doc]
    text = _doc(doc)
    m = re.search(head, text, re.M)
    assert m, f"{doc}: the heading of the bonded model is no longer there"
    for stale in ("published parameters", "parámetros publicados"):
        assert stale not in m.group(1), \
            f"{doc}: the heading is stale again: {m.group(0)}"
    body = text[m.end():m.end() + 600]
    assert _said(lit, body, doc) == len(_from_outside())
    assert _said(der, body, doc) == len(_derived())


def test_f901_the_metalsites_docstring_does_not_promise_only_published_sets():
    """`metalsites.py` ships inside the package. Its first line said
    "published parameters" and its fourth paragraph said the Fe-S ones are
    "NOT published, DERIVED here": the header denied the body."""
    doc = re.sub(r"\s+", " ", metalsites.__doc__ or "")
    assert doc, "metalsites lost its docstring"
    assert not doc.startswith(STALE_METAL_SITES)
    assert "freely downloadable" not in doc, (
        "the wording the scientific review of F900 rejected is back: the "
        "source of fe4s4-swart stopped answering in November 2026")
    assert _said(r"(\w+) come from outside", doc, "metalsites.__doc__") \
        == len(_from_outside())
    assert _said(r"(\w+) were derived here", doc, "metalsites.__doc__") \
        == len(_derived())


# --------------------------------------------------------------------------- #
# F902: the --help of --keep-ions                                              #
# --------------------------------------------------------------------------- #
def test_f902_the_keep_ions_help_no_longer_sends_the_fes_to_mcpb():
    text = _help("--keep-ions")
    assert STALE_KEEP_IONS not in text, "the stale claim is back"
    assert "--metal-sites" in text, (
        "the help has to name the route that does cover those centres")
    assert "--fes-state" in text


def test_f902_the_fes_route_is_files_on_disk_and_no_qm():
    """What the new sentence asserts, checked against the tree instead of the
    prose: every state of every Fe-S cluster resolves to a package that ships
    with its parameter files, so `separate` builds the site by reading them."""
    for (resname, state), name in metalsites.FES_PACKAGES.items():
        assert name in metalsites.PACKAGES, f"{resname}/{state}: no package"
        pq = metalsites.PACKAGES[name]
        files = [f for _, f in pq.get("mol2", [])] + list(pq.get("frcmod", []))
        assert files, f"{name}: the package declares no parameter file"
        for fname in files:
            assert (METAL_DIR / name / fname).is_file(), \
                f"{name}/{fname} does not ship: the site could not be built"



def _detector(**kw):
    """A `_Detector` with nothing around the site: the geometry helpers that
    each branch calls are replaced by the tests."""
    base = dict(protein=[], waters=[], het={}, keep_ions=False,
                zn_water=None, mcpb=True, fes_state="ox")
    base.update(kw)
    return metalsites._Detector(**base)


_FE = argparse.Namespace(element="FE", name="FE1")
_ZN = argparse.Namespace(element="ZN", name="ZN")


@pytest.mark.parametrize("found", [True, False])
def test_f902_the_fes_branch_never_queues_mcpb(monkeypatch, found):
    """The other half of "no QM" (scientific review): the Fe-S branch must
    not be able to queue the site for MCPB.py, even with --metal-sites mcpb
    and whether or not the cluster matches the package. Only `_zn` and the
    monatomic fall-through do that. F925: by calling the branch, not by
    reading its source."""
    site = object()
    monkeypatch.setattr(metalsites, "_fes_site",
                        lambda *a, **k: site if found else None)
    d = _detector()
    got = d.site_for(("A", 401, "", "FES"), [_FE, _FE])
    assert got is (site if found else None)
    assert d.pending_mcpb == [] and d.pending_heme == []


def test_f902_the_two_helps_agree_on_what_mcpb_builds():
    """Scientific review: `--keep-ions` said `--metal-sites` "runs MCPB.py
    only where there is none" and `--metal-sites` said `mcpb` builds "the
    MONATOMIC metals without a package". Both cannot be true: with
    `--metal-sites mcpb` the haems b and c without a package go to MCPB too
    (`_heme_b`/`_heme_c` -> `pending_heme` -> `mcpb_heme_site`), and nothing
    runs MCPB under the default `auto`."""
    metal, ions = _help("--metal-sites"), _help("--keep-ions")
    assert "the monatomic metals and the haems b/c" in metal, (
        "the help still says `mcpb` builds only the monatomic metals")
    assert "with --metal-sites mcpb, runs MCPB.py" in ions, (
        "the help of --keep-ions does not say that MCPB needs the mcpb mode")
    # measured, not read off the help: these are the two branches that queue
    # a haem for MCPB (F925: by calling them, not by reading their source)
    for resname in (metalsites.HEME_B, metalsites.HEME_C):
        assert _queued_haems(resname) == 1, resname
    # and the other haems have no automatic route at all, which the help says
    assert "molechestra mcpb" in ions and "siroheme" in ions
    assert set(metalsites.OTHER_HEMES), "OTHER_HEMES disappeared"


def _queued_haems(resname) -> int:
    """How many haems the branch of `resname` queues for MCPB when its
    builder answers with an MCPB request (a dict for haem b, always for haem
    c)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(metalsites, "_heme_site", lambda *a, **k: {"mcpb": 1})
        mp.setattr(metalsites, "heme_c_site", lambda *a, **k: {"mcpb": 1})
        d = _detector(heme_state="ox")
        assert d.site_for(("A", 1, "", resname), [_FE]) is None
        return len(d.pending_heme)


def test_f902_keep_ions_does_not_touch_the_fes_decision(monkeypatch):
    """The other half of the sentence: `--keep-ions` is about the MONATOMIC
    ions. `_fes` never reads it (only `_zn` does), so asking for the
    non-bonded model does not take an Fe-S cluster away from its package.
    F925: by calling the branches with and without --keep-ions, not by
    reading their source."""
    site, zaff = object(), object()
    monkeypatch.setattr(metalsites, "_fes_site", lambda *a, **k: site)
    zaff_calls = []
    monkeypatch.setattr(metalsites, "_zaff_site",
                        lambda *a, **k: zaff_calls.append(a) or zaff)
    for keep in (False, True):
        d = _detector(keep_ions=keep, mcpb=False)
        assert d.site_for(("A", 401, "", "FES"), [_FE, _FE]) is site, (
            "_fes now depends on keep_ions: the help of --keep-ions has to "
            "say so")
        assert d.warnings == []
    # and `_zn` does read it: with --keep-ions the Zn stays non-bonded
    assert _detector(keep_ions=False, mcpb=False).site_for(
        ("A", 402, "", "ZN"), [_ZN]) is zaff
    assert _detector(keep_ions=True, mcpb=False).site_for(
        ("A", 402, "", "ZN"), [_ZN]) is None
    assert len(zaff_calls) == 1
