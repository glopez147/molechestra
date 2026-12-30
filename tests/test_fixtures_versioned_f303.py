"""F303: `*.prmtop` / `*.inpcrd` of .gitignore (pipeline outputs) also hid the
test fixture `restraints_peptide.prmtop/.inpcrd`: it existed only in the PC
working copy, and `test_masks_resolve_to_the_right_atoms` failed in every other
checkout (a fresh worktree, the remote copies, GitHub)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


def test_f303_no_test_fixture_is_ignored_by_git():
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    root = Path(__file__).parent.parent
    if subprocess.run([git, "rev-parse"], cwd=root,
                      capture_output=True).returncode != 0:
        pytest.skip("not a git checkout")
    files = [str(f.relative_to(root)) for f in FIX.rglob("*") if f.is_file()
             and "__pycache__" not in f.parts]
    out = subprocess.run([git, "check-ignore", "--no-index", *files], cwd=root,
                         capture_output=True, text=True).stdout.split()
    assert out == [], f"test fixtures ignored by .gitignore: {out}"
