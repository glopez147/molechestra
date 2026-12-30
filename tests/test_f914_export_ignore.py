"""F914: the public tree is cut by ``git archive``, and its cut is the policy.

The public repository starts from ONE commit built with ``git archive`` of the
private one (``tools/publish/export_public.sh``). What ``git archive`` leaves
out is the ``export-ignore`` attribute of ``.gitattributes``; what is internal
is ``tests/publication_policy.py``. Two lists of the same thing drift apart, so
the block of ``.gitattributes`` is generated from the policy
(``publication_policy.export_ignore_lines``) and these tests hold them
together from both sides:

a) the block written in ``.gitattributes`` IS the generated one, verbatim;
b) git agrees: over every tracked file, ``git check-attr export-ignore`` is set
   exactly on the files ``is_internal`` names (no internal file published, no
   published file dropped), and the same holds for probe paths that do not
   exist yet (a new ``*_ES.md``, a new file in an internal tree);
c) the ``eol=lf`` rule the file was created for (2026-11-17) is still there.

In the public repository the internal files are absent, so (b) is checked on
an empty set there and on the probes, which is still the whole rule.
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

import publication_policy as policy
from publication_policy import ROOT, is_internal

GITATTRIBUTES = ROOT / ".gitattributes"
MARKER = "# --- publication boundary (F914) ---"


def _block() -> list[str]:
    text = GITATTRIBUTES.read_text(encoding="utf-8")
    assert MARKER in text, f".gitattributes has no {MARKER!r} block"
    lines = text.split(MARKER, 1)[1].splitlines()
    return [ln for ln in lines if ln.strip() and not ln.startswith("#")]


def _export_ignored(paths: list[str]) -> set[str]:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "check-attr", "--stdin", "-z", "export-ignore"],
        input="\0".join(paths).encode("utf-8"), capture_output=True, check=False)
    if proc.returncode != 0:
        pytest.skip("not a git checkout: git check-attr has nothing to read")
    out = proc.stdout.decode("utf-8").split("\0")
    # -z output: path, attribute, value, path, attribute, value, ...
    return {out[i] for i in range(0, len(out) - 2, 3) if out[i + 2] == "set"}


def test_f914_the_block_is_the_policy():
    expected = policy.export_ignore_lines()
    assert _block() == expected, (
        "the export-ignore block of .gitattributes is not the one the policy "
        "generates; replace it with:\n" + "\n".join(expected))


def test_f914_eol_lf_is_still_there():
    text = GITATTRIBUTES.read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in text.splitlines()


def test_f914_git_cuts_exactly_the_internal_files():
    files = policy.tracked_files()
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list to audit")
    ignored = _export_ignored(files)
    internal = {f for f in files if is_internal(f)}
    assert ignored - internal == set(), "export-ignored but published per policy"
    assert internal - ignored == set(), "internal per policy but would be exported"


@pytest.mark.parametrize("rel", [
    "NEW_DOC_ES.md",                      # a translation that does not exist yet
    "docs/guide_es.md",
    "informes/2027/new_report.md",
    "tools/sync/new_script.sh",
    "tools/presentation/new_fig.py",
    ".claude/skills/new/SKILL.md",
    "STATUS.md",
])
def test_f914_new_internal_paths_are_cut(rel):
    assert is_internal(rel)
    assert rel in _export_ignored([rel])


@pytest.mark.parametrize("rel", [
    "README.md", "MANUAL.md", "ANALISIS.md", "PROJECT.md", ".gitattributes",
    "tools/validation/freesolv/prepare.sh", "tools/publish/export_public.sh",
    "tests/publication_policy.py", "molechestra/cli.py",
])
def test_f914_published_paths_are_kept(rel):
    assert not is_internal(rel)
    assert rel not in _export_ignored([rel])
