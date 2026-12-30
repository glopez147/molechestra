"""F570: no versioned file may carry a real user's home or a private hostname.

The repository will be made public. A log committed by accident (an absolute
``/home/<user>/miniconda3/...`` path written by packmol-memgen) showed that
nothing guarded the tree. This test walks every file that git tracks (binary
files skipped) and fails on:

* a home directory with a real account name, ``/home/<name>``,
  ``/Users/<name>`` or ``C:\\Users\\<name>``. Placeholders are allowed: the
  ``usuario1..3`` that ``tests/test_f211_public_bundle.py`` uses on purpose,
  ``<user>`` and the other obviously fake names listed in ``PLACEHOLDERS``.
  ``~`` never matches.
* the remote hostname of the lab server (only its ssh alias may be written).

F860 added a second, narrower audit. Over the trees that are published AS the
software (``DISTRIBUTED``) not even the ssh alias may be written, because the
reader of the published code cannot resolve it: a machine is named by its
hardware, a validation tree by ``$MOLECHESTRA_VALIDATION_BASE`` and a decision by
the project and its date. The internal logbooks are out of that list and go
on naming the machines.

F906 widened that second audit to **every published file**. F860 left the
logbooks out because "their publication is not decided"; on 2026-12-23 it was
decided for ``PROJECT.md``, which the README points at as the master document,
and nothing noticed that the guard did not cover it. So the rule is stated the
other way round now: a file that is published is audited, logbook or not, and
the exceptions live in ``publication_policy.INFRASTRUCTURE_EXEMPT`` with their
reason. The files that stay private (``STATUS.md``, ``contexto_molechestra_ES.md``,
``AGENTES.md``, the ``*_ES`` copies, the internal trees) are not audited,
because they are not published.

Without git (an sdist, a tarball) there is nothing to walk and the test skips.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import re
import warnings
from pathlib import Path

import pytest

import publication_policy

ROOT = Path(__file__).resolve().parents[1]

#: home directories followed by an account-like name, with either separator
#: (regexes such as ``/home/[a-z]`` and ellipses such as ``/home/...`` in
#: the docs are not names)
RE_HOME = re.compile(r"(?:^|[^A-Za-z0-9_])(?:home|Users)[/\\]+([A-Za-z0-9_$<{][A-Za-z0-9_.$<>{}-]*)")

#: account names that are placeholders, not people (compared lowercased)
PLACEHOLDERS = frozenset({
    "usuario", "usuario1", "usuario2", "usuario3", "<usuario>",
    "user", "<user>", "$user", "${user}", "someone", "x",
})

#: the lab machines' real hostnames, as the SHA-256 of their lower-case
#: spelling. Every machine is written by its ssh alias (``MACHINE_ALIAS_DIGESTS``,
#: below, and not even that in the published trees); the names the machines
#: answer with are private. Compared case-insensitively: the one of the GPU
#: station was written in capitals and the audit of 2026-12-22 found it alive
#: in the tree (F570 had only ever known one hostname).
#:
#: F915: until 2026-12-26 they were written here in two pieces each, which
#: kept this file from matching itself but published both names with the test
#: suite. A digest keeps the guard and leaves the names out. It is not
#: secrecy (a short hostname can be guessed and hashed); it keeps them out of
#: grep, search engines and the public tree.
PRIVATE_HOSTNAME_DIGESTS = frozenset({
    "19b16f9763306b25fe6c21a584ba4fd6fa0ee43b7bdaef1ddc999cca7fea3fea",
    "74187746c565441fa1b6b78499cf099c3b1bc2bae7a5d98dc65be3c40e6417d1",
})

#: what a hostname is made of: tokens split on anything that is not a letter,
#: a digit or a hyphen ("host.local", "user@host", "(host)")
RE_HOST_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_hostnames(text: str, digests=PRIVATE_HOSTNAME_DIGESTS) -> list[str]:
    """Tokens of ``text`` whose digest is a private hostname's. A token with
    hyphens is tried whole and by every run of its pieces, so a hostname is
    found inside ``<hostname>-pc`` or ``old-<hostname>``."""
    hits = []
    for token in RE_HOST_TOKEN.findall(text.lower()):
        pieces = token.split("-")
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces) + 1):
                cand = "-".join(pieces[i:j])
                if _sha256(cand) in digests:
                    hits.append(cand)
    return hits

#: a person's e-mail address. The author's institutional address in
#: ``CITATION.cff`` is deliberate (it is the citation metadata), so that file
#: is audited for everything else; any other address is a leak. A commit's
#: author e-mail is git metadata, not a file, and is not reached from here.
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

#: addresses that are not a person: examples, placeholders and mailing lists
#: of the tools molechestra drives (they appear in citations and error messages)
EMAIL_OK = re.compile(r"(?i)^(?:you|user|name|someone|me|a)@"
                      r"|@(?:example\.(?:com|org)|host|server|domain)\b")

#: how a machine is reached. Only spellings that mean nothing else: the
#: directives of ``~/.ssh/config`` that name a host, and ``user@host`` or a
#: port on an ssh command line. ``User`` and ``Port`` on their own are left
#: out: they start ordinary English sentences (LICENSE, docstrings). The
#: directive must be followed by ONE token and then the end of the line, as a
#: config file writes it: prose keeps going ("hostname viejo de <alias> en 642",
#: in STATUS.md, matched the first version of this and failed the merge).
RE_SSH = re.compile(r"(?im)^[ \t]*(?:HostName|ProxyJump|IdentityFile)[ \t]+\S+[ \t]*$"
                    r"|\bssh\s+(?:-[A-Za-z]+\s+)*-p\s*\d"
                    r"|\bssh\s+[A-Za-z0-9._-]+@[A-Za-z0-9.-]+")

#: files not audited: this test itself, whose parametrised cases carry fake
#: homes on purpose (it only passed on its branch because it was not tracked
#: yet when it ran; caught at the merge, 2026-12-09)
NOT_AUDITED = frozenset({"tests/test_f570_no_private_paths.py"})

# --------------------------------------------------------------------------
# F860: the same leak one layer up. The checks above look for things that are
# secret (a home, a hostname, an address); these look for things that are
# merely PRIVATE INFRASTRUCTURE and that a reader of the published code can
# neither reach nor check: the ssh aliases of the three machines molechestra was
# developed on, and the author's scratch tree on them.
#
# A measurement made ON a machine is scientific provenance and is kept: what
# the reader needs is the hardware ("the GPU station (RTX 5080)"), not the
# alias that only resolves inside one ~/.ssh/config.
# --------------------------------------------------------------------------

#: the ssh aliases of the lab machines, as ``{SHA-256 of the lower-case
#: alias: its length}``. Compared case-insensitively: the lab server's alias is
#: written both in capitals and in lower case in the internal logbooks, and it
#: is one machine.
#:
#: F922: until 2026-12-29 they were written here as ``"xxx" + "yyy"``, the
#: trick F915 had just removed for the hostnames: it kept the file from
#: matching itself and published the three aliases with the test suite. The
#: length is kept so that the guard can look for an alias INSIDE a word, as
#: the substring test it replaces did; it says nothing a guess of a short alias
#: would not. As with F915, this keeps the aliases out of grep and of the
#: public tree, it is not secrecy.
MACHINE_ALIAS_DIGESTS = {
    "094cec8d07e0f5acffe255690da55e6ad7e76653897c6642648f859f700158f6": 8,
    "7a59db8bb5d772d27927e506c2518cd123a4475c1bd6dc2f4aa4d02afa7fbb4c": 4,
    "0711fda8f654c73031d4e5cc54e36f7d3d3a447391af8435f5489c7e9d926e75": 5,
}

#: an alias is letters and digits, so every occurrence of one lies inside a
#: single run of them
RE_ALNUM = re.compile(r"[a-z0-9]+")


def alias_digests(*aliases: str) -> dict[str, int]:
    """``MACHINE_ALIAS_DIGESTS`` for made-up aliases (the unit tests)."""
    return {_sha256(a.lower()): len(a) for a in aliases}


@functools.lru_cache(maxsize=None)
def _aliases_in_token(token: str, digests: frozenset) -> tuple[str, ...]:
    lengths = {n for _, n in digests}
    wanted = {d for d, _ in digests}
    return tuple(token[i:i + n] for n in sorted(lengths)
                 for i in range(len(token) - n + 1)
                 if _sha256(token[i:i + n]) in wanted)


def find_aliases(text: str, digests=None) -> list[str]:
    """Every alias written in ``text``, whole or inside a longer word
    ("<alias>s", "<alias>_md"), in any case. One hash per window of each
    alias length over the DISTINCT words of the text, cached across files."""
    frozen = frozenset((digests or MACHINE_ALIAS_DIGESTS).items())
    hits = []
    for token in set(RE_ALNUM.findall(text.lower())):
        hits += _aliases_in_token(token, frozen)
    return hits


#: how each machine is named instead, so the replacement is one word away
MACHINE_NAMES = ("the GPU station (RTX 5080)", "the lab server (RTX 2080 "
                 "SUPER)", "the shared workstation (RTX 4080)")

#: a personal scratch tree, ``~/<handle>_md/...``. The validation scripts take
#: their base from ``$MOLECHESTRA_VALIDATION_BASE`` (see ``tools/README.md``), so
#: no run depends on one account's layout. ``~/<user>_md`` is a placeholder
#: and allowed; ``~/mdprep_validation`` does not match at all.
RE_HANDLE_TREE = re.compile(r"~/([A-Za-z0-9_.$<{][A-Za-z0-9_.$<>{}-]*)_md"
                            r"(?![A-Za-z0-9_])")

#: the maintainer's given name. In the published trees a decision is the
#: PROJECT's ("project decision, 2026-11-28"): the date is the provenance, the
#: name is not, and it already has its two legitimate places (LICENSE and
#: CITATION.cff, neither of which is audited here).
PERSONAL_NAME = "Gon" + "zalo"

#: what is published as the software: the installed package, the scripts
#: distributed with it, the test suite and the two English documents that go
#: with them. The internal logbooks (``STATUS.md``, ``contexto_molechestra_ES.md``,
#: ``AGENTES.md``, the ``_ES`` translations and the deployment notes of the
#: GPU station) name the machines on purpose and are not audited for this.
#: ``LICENSE`` and ``CITATION.cff`` carry the author's name because that is
#: what they are for, and are out of this list too.
#:
#: F897 moved the list to ``tests/publication_policy.py``, which is the single
#: source of truth of what gets published: this one was the first half of it
#: and the other half was prose in ``STATUS.md``.
DISTRIBUTED = publication_policy.DISTRIBUTED

#: F906: the wider scope. Not a second list -- a predicate over the same
#: module: published, and not one of the files exempted there with a reason.
infrastructure_audited = publication_policy.infrastructure_audited
INFRASTRUCTURE_EXEMPT = publication_policy.INFRASTRUCTURE_EXEMPT


def find_infrastructure(text: str, digests=None) -> list[str]:
    """Private-infrastructure strings in ``text``: a machine's ssh alias, a
    personal ``~/<handle>_md`` tree, or the maintainer's given name."""
    low = text.lower()
    hits = find_aliases(text, digests)
    hits += [m.group(0) for m in RE_HANDLE_TREE.finditer(text)
             if m.group(1).lower() not in PLACEHOLDERS]
    if PERSONAL_NAME.lower() in low:
        hits.append(PERSONAL_NAME)
    return hits


def _tracked_files() -> list[str]:
    """F897: one walker of the tree, in ``publication_policy``."""
    files = publication_policy.tracked_files(ROOT)
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list to audit")
    return files


def _text(path: Path) -> str | None:
    """File content as text, or None for binaries and missing files."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def find_private(text: str, emails: bool = True) -> list[str]:
    """Private strings in ``text``: real homes, private hostnames, a person's
    e-mail address and ssh connection details.

    ``emails=False`` skips the address check, for the one file whose addresses
    are citation metadata.
    """
    hits = [m.group(0).strip() for m in RE_HOME.finditer(text)
            if m.group(1).lower() not in PLACEHOLDERS]
    hits += find_hostnames(text)
    if emails:
        hits += [m.group(0) for m in RE_EMAIL.finditer(text)
                 if not EMAIL_OK.search(m.group(0))]
    hits += [m.group(0).strip() for m in RE_SSH.finditer(text)]
    return hits


#: made-up aliases standing in for the real ones in the unit tests: the real
#: ones are no longer written in the published tree (F922)
_A = ("gpubox7", "labsrv3", "wkst9")
_FAKE_ALIASES = alias_digests(*_A)


@pytest.mark.parametrize("text, expected", [
    ("Execution line: /home/alice/miniconda3/bin/packmol-memgen", True),
    ("worktree C:\\Users\\Alice\\Claude\\worktrees", True),
    ("git -C C:/Users/Alice/Claude log", True),
    ("/Users/alice/Library", True),
    ("prefix: /home/usuario2/anaconda3/envs/mdprep", False),
    ("/home/<user>/amber26/amber.sh", False),
    ("~/amber26/amber.sh and $HOME/x", False),
    ("the path /home/x/sys/bilayer.pdb", False),
    (f"ssh {_A[0]} and ssh {_A[1]} are the aliases",
     False),
    ("write to someone@example.com for help", False),
    ("    HostName 10.0.0.1", True),
    ("    ProxyJump " + _A[2], True),
    ("ssh -p 22222 someone@a.host.uy", True),
    (f"ssh {_A[0]} 'nvidia-smi'", False),
    # prose, not a config: the first version of the ssh pattern matched
    # "hostname viejo de <alias> en 642 commits" in STATUS.md and failed a merge
    (f"  hostname viejo de {_A[1]} en 642 commits", False),
    ("the hostname was in the tree since the root commit", False),
    ("User P must accept the licence", False),
    ("the user running molechestra", False),
])
def test_find_private_detects_homes_and_hostnames(text, expected):
    assert bool(find_private(text)) is expected


#: a made-up hostname standing in for the private ones in the tests below:
#: the real names are no longer written anywhere in the tree (F915)
_FAKE = frozenset({_sha256("node7-ub"), _sha256("bigbox9")})


@pytest.mark.parametrize("text, expected", [
    ("hostname node7-ub", ["node7-ub"]),
    ("host        BIGBOX9  (alias)", ["bigbox9"]),
    ("prompt: user@bigbox9:~$", ["bigbox9"]),
    ("the old-node7-ub.local disk", ["node7-ub"]),
    ("bigbox9-pc", ["bigbox9"]),
    ("node7 and ub, separately", []),          # pieces are not the name
    ("bigbox99", []),                          # nor a longer token
])
def test_f915_hostnames_are_found_by_digest(text, expected):
    assert find_hostnames(text, _FAKE) == expected


def test_f915_the_digests_are_sha256():
    assert len(PRIVATE_HOSTNAME_DIGESTS) == 2
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in PRIVATE_HOSTNAME_DIGESTS)


def test_f570_a_persons_email_is_a_leak_but_the_citation_one_is_not():
    """The author's address belongs in CITATION.cff and nowhere else."""
    cff = _text(ROOT / "CITATION.cff")
    if cff is None:
        pytest.skip("CITATION.cff is not in this checkout")
    assert "@" in cff, "CITATION.cff lost its contact address"
    assert not find_private(cff, emails=False)
    assert find_private("contact: someone.real@gmail.com")


def test_f570_no_private_paths_in_tracked_files():
    offenders = {}
    for rel in _tracked_files():
        if rel in NOT_AUDITED:
            continue
        text = _text(ROOT / rel)
        if text is None:
            continue
        hits = find_private(text, emails=(rel != "CITATION.cff"))
        if hits:
            offenders[rel] = sorted(set(hits))[:3]
    assert not offenders, (
        "versioned files carry a real home, a private hostname, a person's "
        "e-mail address or ssh connection details (use ~ or a placeholder such "
        f"as /home/<user>, and name a machine by its ssh alias): {offenders}")


@pytest.mark.parametrize("text, expected", [
    (f"measured on {_A[0]} with 1CRN", True),
    (f"the NTFS of {_A[1].upper()} refuses chmod", True),
    (f"built on {_A[2]}, 10 threads", True),
    (f"the {_A[0]}s and ~/{_A[2]}_md/x", True),  # inside a word, as before
    (f"rsync to {_A[1]}:/data", True),
    ("measured on the GPU station (RTX 5080) with 1CRN", False),
    ("B=~/jdoe_md/validation/freesolv", True),
    ('B="${MOLECHESTRA_VALIDATION_BASE:-$HOME/mdprep_validation}/freesolv"', False),
    ("~/<user>_md/freesolv", False),
    ("~/mdprep_sync and ~/pruebas_mdprep stay", False),
    ("decision of " + "Gon" + "zalo, 2026-11-28", True),
    ("project decision, 2026-11-28", False),
    ("the gpubox reads 7 um", False),          # the pieces, apart
])
def test_find_infrastructure_detects_aliases_trees_and_the_name(text, expected):
    assert bool(find_infrastructure(text, _FAKE_ALIASES)) is expected


def test_f922_aliases_are_found_by_digest_in_any_case():
    assert find_aliases(f"on {_A[0].upper()}-pc", _FAKE_ALIASES) == [_A[0]]
    assert find_aliases("gpubox and 7", _FAKE_ALIASES) == []
    assert find_aliases(f"x{_A[1]}y", _FAKE_ALIASES) == [_A[1]]


def test_f922_the_alias_digests_are_sha256():
    assert len(MACHINE_ALIAS_DIGESTS) == len(MACHINE_NAMES) == 3
    for digest, length in MACHINE_ALIAS_DIGESTS.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert isinstance(length, int) and length > 0


def test_f860_the_published_trees_do_not_name_the_lab_machines():
    """``molechestra/``, ``tools/`` and ``tests/`` go out as the software: a
    reader cannot resolve an ssh alias of ours and cannot write into another
    account's ``~/<handle>_md``. F860: both were all over them (the error
    messages of dockengines/membrane and the JSON of sitecheck printed one to
    the user on every run)."""
    offenders = {}
    for rel in _tracked_files():
        if rel in NOT_AUDITED or not rel.startswith(DISTRIBUTED):
            continue
        hits = find_infrastructure(rel)          # the file name itself
        text = _text(ROOT / rel)
        if text is not None:
            hits += find_infrastructure(text)
        if hits:
            offenders[rel] = sorted(set(hits))[:3]
    assert not offenders, (
        "published files name a lab machine by its ssh alias, a personal "
        f"~/<handle>_md tree or the maintainer: {offenders}. Name the "
        f"hardware instead ({', '.join(MACHINE_NAMES)}), take the base from "
        "$MOLECHESTRA_VALIDATION_BASE (tools/README.md) and write 'project "
        "decision, <date>'.")


def test_f906_no_published_file_names_the_lab_machines():
    """The same audit over EVERYTHING that is published, not only over the
    trees that go out as the software.

    F906: ``PROJECT.md`` is published from 2026-12-23 and was carrying 163
    lines with an ssh alias, a personal validation tree or the maintainer's
    given name, because F860 had deliberately left the logbooks out of its
    scope. The scope is now a predicate of ``publication_policy``: published
    and not exempt there.
    """
    offenders = {}
    for rel in _tracked_files():
        if rel in NOT_AUDITED or not infrastructure_audited(rel):
            continue
        hits = find_infrastructure(rel)          # the file name itself
        text = _text(ROOT / rel)
        if text is not None:
            hits += find_infrastructure(text)
        if hits:
            offenders[rel] = sorted(set(hits))[:3]
    assert not offenders, (
        "files that go to the public repository name a lab machine by its ssh "
        f"alias, a personal ~/<handle>_md tree or the maintainer: {offenders}."
        f" Name the hardware instead ({', '.join(MACHINE_NAMES)}), take the "
        "base from $MOLECHESTRA_VALIDATION_BASE (tools/README.md) and write "
        "'project decision, <date>'. A file that genuinely has to keep one "
        "goes to publication_policy.INFRASTRUCTURE_EXEMPT with its reason, "
        "and a file that is not published goes to INTERNAL_FILES.")


@pytest.mark.parametrize("rel", sorted(INFRASTRUCTURE_EXEMPT))
def test_f906_the_exemptions_are_still_needed(rel):
    """An exemption that no longer matches anything is a hole: the file could
    go back to naming a machine and nothing would say so. Same discipline as
    ``publication_policy.SPANISH_PENDING``."""
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} is not in this checkout")
    assert not publication_policy.is_internal(rel), (
        f"{rel} is internal now: it is not published, so it does not need an "
        "exemption from an audit of published files")
    text = _text(path)
    hits = find_infrastructure(rel) + (find_infrastructure(text) if text else [])
    assert hits, (
        f"{rel} no longer names a machine, a personal tree or the "
        "maintainer: take it off INFRASTRUCTURE_EXEMPT so the audit covers "
        "it again")


# --------------------------------------------------------------------------
# F922: an alias written in pieces is still written. ``"xxx" + "yyy"`` kept a
# file from matching the audits above and put the alias in the public tree
# all the same: the policy module named the GPU station's folder that way, and
# this file the three aliases. The audits above read text; these read what the
# code would BUILD from its literals.
# --------------------------------------------------------------------------

#: string literals that a language joins: Python and C by juxtaposition,
#: Python, JavaScript and Java by ``+``, the shell by juxtaposition with no
#: space. Each literal on one line; the joined value is the inner texts.
RE_JOINED_LITERALS = re.compile(
    r"""(?:"[^"\n]*"|'[^'\n]*')(?:[ \t]*\+?[ \t]*(?:"[^"\n]*"|'[^'\n]*'))+""")
RE_ONE_LITERAL = re.compile(r""""([^"\n]*)"|'([^'\n]*)'""")


def _fold(node) -> str | None:
    """The string a constant expression of str literals evaluates to, or
    None: ``"a" + "b"``, ``"a" "b"`` (the parser joins those) and f-strings
    whose parts are all constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _fold(node.left), _fold(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                value = value.value if value.conversion == -1 \
                    and value.format_spec is None else None
            folded = _fold(value) if value is not None else None
            if folded is None:
                return None
            parts.append(folded)
        return "".join(parts)
    return None


def joined_literals(text: str, python: bool) -> list[str]:
    """What ``text`` builds by joining string literals. For Python every
    constant str expression of the module; for every file (Python included)
    the runs of adjacent literals on one line, with or without ``+``."""
    joined = []
    if python:
        try:
            with warnings.catch_warnings():   # the files' own escapes
                warnings.simplefilter("ignore")
                tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.BinOp, ast.JoinedStr)):
                    folded = _fold(node)
                    if folded is not None:
                        joined.append(folded)
    for m in RE_JOINED_LITERALS.finditer(text):
        joined.append("".join(a or b for a, b in
                              RE_ONE_LITERAL.findall(m.group(0))))
    return joined


@pytest.mark.parametrize("source, python, expected", [
    ('A = "gpu" + "box7"', True, True),
    ('A = ("gpu" + "box" + "7" + "/",)', True, True),
    ('A = "gpu" "box7"', True, True),
    ("A = f\"gpu{'box7'}\"", True, True),
    ('A = "gpu" + x + "box7"', True, False),       # not a constant
    ("echo 'gpu''box7'", False, True),
    ('var a = "gpu" + "box7";', False, True),
    ('"gpu" and "box7" are two words', False, False),
])
def test_f922_an_alias_in_pieces_is_found(source, python, expected):
    built = joined_literals(source, python)
    assert bool([s for s in built if find_aliases(s, _FAKE_ALIASES)]) \
        is expected


def test_f922_no_published_file_spells_an_alias_in_pieces():
    """Every published file, this one and the policy module included: the
    exemption of ``NOT_AUDITED`` is for fake homes, not for aliases."""
    offenders = {}
    for rel in _tracked_files():
        if publication_policy.is_internal(rel):
            continue
        text = _text(ROOT / rel)
        if text is None:
            continue
        built = joined_literals(text, python=rel.endswith(".py"))
        hits = sorted({h for s in built for h in find_aliases(s)})
        if rel in NOT_AUDITED:           # its literal text is not audited
            hits += sorted(set(find_aliases(text)))
        if hits:
            offenders[rel] = len(hits)
    assert not offenders, (
        "published files build the ssh alias of a lab machine out of pieces "
        f"(file: number of aliases): {offenders}. Splitting a name does not "
        "hide it; compare a digest, as MACHINE_ALIAS_DIGESTS does.")
