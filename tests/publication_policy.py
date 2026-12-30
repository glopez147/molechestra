"""What of this repository is published, and what never leaves it (F897).

This module is the **single source of truth** of the publication boundary.
Until today the list lived as prose in ``STATUS.md`` ("prune the internal
folders of the public repo: ..."), which nothing could read and nothing could
check: the project decision of 2026-12-23 ("everything public is in English
and every ``*_ES`` document stays private") was an intention written in a
logbook, and the guard was a human remembering it at publication time.

Anything that needs to know what is published reads it from here: the guardian
of F897 (``tests/test_f897_publication_boundary.py``), the audit of the
distributed trees of F570/F860 (``tests/test_f570_no_private_paths.py``)
and the export-ignore block of ``.gitattributes`` (F914), which ``git archive``
reads to build the public tree (``tools/publish/export_public.sh``).

Sources of each entry are written next to it. In short:

* project decision, 2026-12-09: the files that are not usual in a public
  repository stay private (the logbooks, the prompts, the deployment notes,
  the internal reports and the censuses); ``ANALISIS.md`` and ``PROJECT.md``
  are translated into English for the public version and the Spanish copy is
  renamed ``*_ES.md`` and stays private.
* project decision, 2026-12-10: ``tools/validation/`` goes public with the
  server paths cleaned; ``tools/acceptance/`` stays private because it carries
  inputs of an unpublished project.
* project decision, 2026-12-23: everything public is in English and **every**
  ``*_ES`` version stays private.
* project decision, 2026-12-23: ``PROJECT.md`` goes to the public repository
  with the rule of F860 applied to it (F906). From that day the audit of
  private infrastructure covers **every published file** and the exceptions
  are listed in ``INFRASTRUCTURE_EXEMPT``, instead of covering only the trees
  that are published as the software.
* project decision, 2026-12-24: ``ANALISIS.md`` goes to the public repository
  with the same rule applied to it (F908), and leaves ``INFRASTRUCTURE_EXEMPT``.

The boundary is expressed over the paths ``git ls-files`` prints (POSIX
separators, relative to the repository root).
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------
# the boundary
# --------------------------------------------------------------------------

#: a document whose name ends like this is the Spanish copy of a published
#: one and is private (project decision, 2026-12-23). It is a RULE and not a
#: list on purpose: ``PROJECT_ES.md`` is being written while this is read, and
#: the next translation will not have to touch this file.
INTERNAL_SUFFIXES = ("_es.md", "_es.docx", "_es.txt")

#: whole trees that are not published, by name. The GPU station's folder is
#: not here: it is named after the machine's ssh alias, which no published
#: file may write (F922), and it is recognised by ``SELF_CUT_TREE_DIGESTS``.
INTERNAL_TREES = (
    "informes/",                 # internal reports, in Spanish (2026-12-09)
    "software_landscape/",       # the publishability study and its drafts
    "f191_census/",              # census of a finding, internal working data
    "tools/acceptance/",         # inputs of an unpublished project (2026-12-10)
    "tools/sync/",               # pushes the tree to the lab machines
    "tools/presentation/",       # figures and data of an internal talk
    ".claude/",                  # the assistant's configuration and hooks
)

#: internal top-level trees whose NAME may not be written in a published file
#: (F921), as the SHA-256 of the lower-case folder name: the deployment notes
#: of the GPU station, a folder named after the machine's ssh alias. Until
#: F922 the name was spelled here in pieces, which published it all the same.
#:
#: Each such tree is cut by a ``.gitattributes`` of its own whose rule is
#: ``SELF_CUT_RULE`` -- a pattern without a slash, so it matches every file at
#: every depth, that ``.gitattributes`` included -- so the generated block of
#: the root file never names it. ``git archive`` still emits the bare
#: directory entry (a nested file cannot match the directory that holds it),
#: and ``tools/publish/export_public.sh`` prunes the empty directories it
#: leaves. ``self_cut_trees`` finds them on disk by that rule.
SELF_CUT_TREE_DIGESTS = frozenset({
    "094cec8d07e0f5acffe255690da55e6ad7e76653897c6642648f859f700158f6",
})
SELF_CUT_RULE = "* export-ignore"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_self_cut(rel: str) -> bool:
    """True if the first component of ``rel`` is a self-cut tree (F922)."""
    first = rel.replace("\\", "/").lstrip("/").split("/", 1)[0]
    return _sha256(first.lower()) in SELF_CUT_TREE_DIGESTS


def _rules(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    return [ln.strip() for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def self_cut_trees(root: Path = ROOT) -> list[str]:
    """The top-level folders of ``root`` (``"name/"``) whose own
    ``.gitattributes`` is exactly ``SELF_CUT_RULE``: the trees that cut
    themselves, found without naming them. Empty in the exported tree."""
    try:
        dirs = sorted(d for d in root.iterdir() if d.is_dir())
    except OSError:
        return []
    return [d.name + "/" for d in dirs
            if _rules(d / ".gitattributes") == [SELF_CUT_RULE]]

#: single files that are not published
INTERNAL_FILES = frozenset({
    "CLAUDE.md",                 # instructions for the assistant
    "AGENTES.md",                # how the agents of the project are run
    "STATUS.md",                 # volatile state: runs, PIDs, pending items
    "Protocolo_pipeline_MD_generalizable.docx",   # the originating spec
})

#: what is published AS the software, and is therefore audited the hardest
#: (F860: not even an ssh alias may be written there). A subset of what is
#: published: ``tools/`` as a whole is in the public repository, but three of
#: its folders are internal (above) and are pruned before publishing.
DISTRIBUTED = ("molechestra/", "tools/", "tests/", "MANUAL.md", "README.md")

#: the tree that ``pip install`` copies into site-packages. Everything in it
#: reaches every user of the package, so the language rule has no exceptions
#: here beyond the ones declared in ``SPANISH_PENDING``.
INSTALLED = "molechestra/"

# --------------------------------------------------------------------------
# F906: who is audited for private infrastructure
# --------------------------------------------------------------------------
#
# F860 audited ``DISTRIBUTED`` only, and said in so many words that the
# logbooks were out because "their publication is not decided". On 2026-12-23
# it was decided for one of them: ``PROJECT.md`` goes to the public repository.
# A document that is published is read by people who cannot resolve an ssh
# alias of ours and cannot reach a personal tree inside another account's
# home, so the rule is now stated the other way round: **everything published
# is audited**, and what is not audited is named here with its reason. That
# way the next document that becomes public is covered by default, instead of
# having to be remembered.


#: published files deliberately left OUT of the infrastructure audit, each
#: with the reason. Like ``SPANISH_PENDING``, this is DEBT that is declared and
#: versioned: ``test_f906_the_exemptions_are_still_needed`` fails when an entry
#: stops being necessary, so the list empties itself instead of rotting.
INFRASTRUCTURE_EXEMPT = {
    "LICENSE":
        "the author's name is what a copyright line is for (F860)",
    "CITATION.cff":
        "the author's name and institutional address are the citation "
        "metadata (F570, F860)",
    # .gitattributes left on 2026-12-29 (F921): the GPU station's folder cuts
    # itself with a .gitattributes of its own (SELF_CUT_TREE_DIGESTS), so the root
    # block no longer names it and the audit covers the root file again.
}


def infrastructure_audited(rel: str) -> bool:
    """True if ``rel`` must not name a lab machine, a personal validation tree
    in someone's home or the maintainer (F860 over the distributed trees, F906
    over every other published file)."""
    rel = rel.replace("\\", "/")
    return not is_internal(rel) and rel not in INFRASTRUCTURE_EXEMPT


def is_internal(rel: str) -> bool:
    """True if ``rel`` (a repository-relative, POSIX path) is not published."""
    return internal_reason(rel) is not None


def internal_reason(rel: str) -> str | None:
    """Why ``rel`` is internal, or None if it is published."""
    rel = rel.replace("\\", "/")
    while rel.startswith("./"):           # not lstrip("./"): it would eat the
        rel = rel[2:]                     # dot of .claude/
    low = rel.lower()
    if low.endswith(INTERNAL_SUFFIXES):
        return "a *_ES document: the Spanish copy stays private (2026-12-23)"
    for tree in INTERNAL_TREES:
        if low.startswith(tree.lower()):
            return f"inside {tree}, an internal tree (2026-12-09 / 2026-12-10)"
    if "/" in rel and is_self_cut(rel):
        return ("inside the GPU station's deployment folder, an internal tree "
                "that cuts itself (F921, F922)")
    if rel in INTERNAL_FILES:
        return "an internal document of the project (2026-12-09)"
    return None


def _any_case(text: str) -> str:
    """``_es.md`` -> ``_[Ee][Ss].[Mm][Dd]``: gitattributes patterns are
    case-sensitive on Linux, and ``internal_reason`` compares suffixes in
    lower case."""
    return "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha() else c
                   for c in text)


def export_ignore_lines() -> list[str]:
    """The ``export-ignore`` block of ``.gitattributes`` (F914), derived from
    the boundary above so that it is never written by hand.

    ``git archive`` reads that block to leave the internal half out of the
    public tree (``tools/publish/export_public.sh``). Each tree gets two
    lines: ``/tree`` keeps the empty directory out of the archive, and
    ``/tree/**`` marks every file inside it, which is what ``git check-attr``
    sees when it is asked about a file. The self-cut trees are not named
    here, nor anywhere published: each cuts itself (F921, F922)."""
    lines = []
    for tree in INTERNAL_TREES:
        tree = tree.rstrip("/")
        lines += [f"/{tree} export-ignore", f"/{tree}/** export-ignore"]
    lines += [f"/{name} export-ignore" for name in sorted(INTERNAL_FILES)]
    lines += [f"*{_any_case(suffix)} export-ignore"
              for suffix in INTERNAL_SUFFIXES]
    return lines


def is_distributed(rel: str) -> bool:
    """True if ``rel`` goes out as the software (F860's audit scope)."""
    return rel.replace("\\", "/").startswith(DISTRIBUTED)


# --------------------------------------------------------------------------
# the language rule
# --------------------------------------------------------------------------

#: Spanish function words, with their spaces, so that they cannot match inside
#: an English word ("la" in "formula", "de" in "mode"). The ratio of their
#: occurrences to the word count separates the two languages by more than an
#: order of magnitude on this repository's documents: measured 2026-12-23, the
#: most Spanish-looking English file scores 0.009 and the least Spanish-looking
#: Spanish one 0.036.
SPANISH_WORDS = (" el ", " la ", " los ", " las ", " que ", " para ", " con ",
                 " una ", " del ", " por ", " se ", " es ", " no ", " y ",
                 " de ", " un ", " como ", " sin ", " son ", " cada ")

#: above this fraction a text is Spanish. Halfway (on a log scale) between the
#: two measured populations.
SPANISH_THRESHOLD = 0.03

#: below this many words the ratio is noise (a 10-word file with one " de "
#: scores 0.1)
SPANISH_MIN_WORDS = 40


def spanish_fraction(text: str) -> float:
    """Occurrences of Spanish function words per word of ``text``."""
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    words = len(low.split())
    if words < SPANISH_MIN_WORDS:
        return 0.0
    return sum(low.count(w) for w in SPANISH_WORDS) / words


def looks_spanish(text: str) -> bool:
    return spanish_fraction(text) > SPANISH_THRESHOLD


#: which published files the language rule is checked on. ``.py`` is left out:
#: ``methods.py`` writes the methods section in Spanish as well on purpose
#: (it is a feature) and the tests that check that output assert in Spanish.
#: ``.txt`` under ``tools/`` is the raw output of a validation campaign -- a
#: result file, not a document; rewriting one would rewrite evidence.
LANGUAGE_SUFFIXES = (".md", ".rst")


def language_checked(rel: str) -> bool:
    """True if ``rel`` is a published file the language rule applies to:
    every document, plus everything that is not source code inside the
    installed package."""
    rel = rel.replace("\\", "/")
    if is_internal(rel):
        return False
    if rel.lower().endswith(LANGUAGE_SUFFIXES):
        return True
    return rel.startswith(INSTALLED) and not rel.endswith(".py")


#: published files that are still in Spanish, with the finding that owns each.
#: This is DEBT, declared and versioned instead of silent: the guardian checks
#: that every entry is still there and still Spanish, so a file that gets
#: translated fails the suite until it is taken off this list.
SPANISH_PENDING = {
    "tools/translation_glossary.md":
        "F897: the glossary used to translate the repository. Pending "
        "decision: translate it or move it to INTERNAL_FILES",
}


# --------------------------------------------------------------------------
# the tree
# --------------------------------------------------------------------------

def tracked_files(root: Path = ROOT) -> list[str] | None:
    """Every path ``git ls-files`` prints, or None outside a git checkout
    (an sdist, a tarball): there the caller has nothing to audit and skips."""
    if shutil.which("git") is None:
        return None
    proc = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                          capture_output=True, check=False)
    if proc.returncode != 0:
        return None
    return [p for p in proc.stdout.decode("utf-8").split("\0") if p]


def read_text(rel: str, root: Path = ROOT) -> str | None:
    """``rel`` as text, or None for a binary or an unreadable file."""
    try:
        data = (root / rel).read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")
