"""F916-F918: the scan of the exported public tree (``tools/publish/scan_export.py``).

F916: a file that is not one of the known binary formats but carries a NUL
byte in its first 8 KiB (an MDL ``.sdf`` written by Marvin, a NetCDF restart)
was skipped without a word, so a home directory inside it was never looked at.

F917: the scan imports ``tests/publication_policy.py`` FROM the exported tree,
and that import wrote ``tests/__pycache__/*.pyc`` into it. ``export_public.sh
--init`` then commits the tree with ``git add .``: a ``.pyc`` carries the
absolute path of its source, so the first public commit would have shipped the
maintainer's local directory, written by the very scan meant to keep it out.

F918: the reviewed false positives (the citation e-mail, a public server's
address, placeholder homes in the tests) lived nowhere: every run needed the
same ``--allow`` flags retyped. They are now ``tools/publish/scan_allow.txt``,
each with its reason, and the test at the end runs the scan over the published
half of THIS checkout, so a leak fails the suite the day it is written instead
of the day of publication.
"""
from __future__ import annotations

import importlib.util
import re
import sys

import pytest

import publication_policy as policy
from publication_policy import ROOT

SCAN = ROOT / "tools" / "publish" / "scan_export.py"
ALLOW = ROOT / "tools" / "publish" / "scan_allow.txt"


def _load():
    spec = importlib.util.spec_from_file_location("scan_export_f916", SCAN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scan_export = _load()


def _tree(tmp_path, files: dict[str, bytes]):
    for rel, data in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return tmp_path


def test_f916_a_file_with_nul_bytes_is_still_scanned(tmp_path, capsys):
    root = _tree(tmp_path, {
        "lib/mol.sdf": b"  Mrv0541\0\0\n written in /home/someone/mols\n"})
    assert scan_export.main([str(root)]) == 1
    assert "lib/mol.sdf:2: home directory: /home/someone" in capsys.readouterr().out


def test_f916_the_hit_names_the_match_not_only_the_line(tmp_path, capsys):
    """An allowance is matched against the printed hit: with only the line in
    it, a placeholder home silenced a real one written on the same line.

    F920: both homes are placeholders of the audit of F570 (``x``, ``someone``),
    so this file does not publish a home that looks like a person's; the scan
    reports every home, so ``someone`` stands for the one not allowed."""
    root = _tree(tmp_path, {
        "a.txt": b"/home/x/demo and /home/someone/data\n"})
    rc = scan_export.main([str(root), "--allow", r": home directory: /home/x ::"])
    out = capsys.readouterr().out
    assert rc == 1
    assert ": home directory: /home/someone ::" in out
    assert ": home directory: /home/x ::" not in out


def test_f917_the_scan_writes_nothing_into_the_tree(tmp_path, monkeypatch):
    # as in a fresh process: the policy is not imported yet
    monkeypatch.delitem(sys.modules, "publication_policy", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    root = _tree(tmp_path, {
        "tests/publication_policy.py": (ROOT / "tests" / "publication_policy.py").read_bytes(),
        "README.md": b"clean\n"})
    scan_export.main([str(root)])
    left = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    assert left == ["README.md", "tests", "tests/publication_policy.py"]


def test_f917_compiled_python_in_the_tree_is_a_hit(tmp_path, capsys):
    root = _tree(tmp_path, {"pkg/__pycache__/m.cpython-310.pyc": b"\x6f\x0d\x0d\x0a"})
    assert scan_export.main([str(root)]) == 1
    assert "compiled python" in capsys.readouterr().out


def test_f918_every_allowance_compiles_and_has_a_reason():
    entries = scan_export.read_allow_file(ALLOW)
    assert entries, "the reviewed allowances are empty"
    reason = False          # a comment opens a group; a blank line ends it
    for line in ALLOW.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            reason = False
        elif line.startswith("#"):
            reason = True
        else:
            re.compile(line)
            assert reason, f"allowance {line!r} has no comment above it saying why"


def test_f918_the_published_half_of_this_checkout_scans_clean():
    files = policy.tracked_files()
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list to scan")
    published = [f for f in files if not policy.is_internal(f)]
    hits = scan_export.scan_files(ROOT, published,
                                  allow=scan_export.read_allow_file(ALLOW))
    assert hits == [], "\n".join(hits)
