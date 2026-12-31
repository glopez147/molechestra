"""F936: the data folders of the package must be packages for setuptools.

``pyproject.toml`` used to list ``packages = ["molechestra",
"molechestra.analysis"]`` and ship ``templates/`` and ``cofactors/`` through
``package-data`` globs. Python sees every folder with an identifier name as an
importable (namespace) package, so ``python -m build`` (setuptools >= 77)
printed one ``WARNING Package 'molechestra.cofactors...' is absent from the
`packages` configuration`` per data folder, and announced that such files may
stop being shipped. The wheel still carried them, on borrowed time.

The fix is namespace discovery (``[tool.setuptools.packages.find]``), the
layout the setuptools guide recommends for data subdirectories
(https://setuptools.pypa.io/en/latest/userguide/datafiles.html, "Subdirectory
for Data Files"), with the git-ignored parameter cache (F913) excluded.

The first tests are static (they run ``find_namespace_packages`` with the
configuration of ``pyproject.toml``, no network). The last one builds a real
wheel with the installed setuptools and skips itself when that setuptools is
older than the one ``[build-system]`` asks for.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from publication_policy import tracked_files

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"

#: folders a run writes under cofactors/ (git-ignored, see .gitignore and F913)
CACHE_DIRS = ("ligands", "cofactors", "residues", "structures", "metal_mcpb")


def _toml():
    try:
        import tomllib
    except ModuleNotFoundError:          # Python 3.10
        tomllib = pytest.importorskip("tomli")
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def _find_cfg() -> dict:
    st = _toml()["tool"]["setuptools"]
    assert "packages" not in st or isinstance(st["packages"], dict), (
        "an explicit `packages` list is back: every data folder has to be in "
        "it or setuptools warns that it is absent (F936)")
    return st["packages"]["find"]


def _discover(root: Path) -> set[str]:
    from setuptools import find_namespace_packages
    cfg = _find_cfg()
    found: set[str] = set()
    for where in cfg.get("where", ["."]):
        found |= set(find_namespace_packages(
            where=str(root / where), include=cfg.get("include", ("*",)),
            exclude=cfg.get("exclude", ())))
    return found


def _tracked_package_files() -> list[str]:
    files = tracked_files()
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list")
    return [f for f in files if f.startswith("molechestra/")]


def test_f936_every_data_folder_is_a_discovered_package():
    """The condition behind the warning: a folder Python could import (every
    part an identifier) that holds a shipped file but is not a package."""
    found = _discover(ROOT)
    missing = set()
    for rel in _tracked_package_files():
        parts = rel.split("/")[:-1]
        if all(p.isidentifier() for p in parts):
            name = ".".join(parts)
            if name not in found:
                missing.add(name)
    assert not missing, f"absent from the discovered packages: {sorted(missing)}"
    # the code subpackages, too (what tests/test_structure.py guarded before)
    assert "molechestra" in found and "molechestra.analysis" in found


def test_f936_discovery_stays_inside_the_package_and_skips_the_cache(tmp_path):
    """tests/, tools/ and the local parameter cache never become packages,
    while published/ (same names one level down) does."""
    pkg = tmp_path / "molechestra"
    for d in ("cofactors/published/ligands", "cofactors/published/residues",
              "templates", "analysis", "__pycache__", "analysis/__pycache__",
              *(f"cofactors/{c}/sub" for c in CACHE_DIRS)):
        (pkg / d).mkdir(parents=True, exist_ok=True)
        (pkg / d / "x.dat").write_text("x\n", encoding="utf-8")
    for d in ("tests", "tools/sync"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "a.py").write_text("\n", encoding="utf-8")
    found = _discover(tmp_path)
    assert {"molechestra.cofactors.published.ligands",
            "molechestra.cofactors.published.residues",
            "molechestra.templates"} <= found
    assert all(n == "molechestra" or n.startswith("molechestra.") for n in found)
    leaked = sorted(n for n in found
                    if "__pycache__" in n
                    or any(n.startswith(f"molechestra.cofactors.{c}")
                           for c in CACHE_DIRS))
    assert not leaked, f"cache or bytecode folders discovered: {leaked}"


def _setuptools_new_enough() -> bool:
    need = re.search(r'"setuptools>=(\d+)"', PYPROJECT.read_text(encoding="utf-8"))
    try:
        import setuptools
    except ModuleNotFoundError:
        return False
    major = int(setuptools.__version__.split(".")[0])
    return need is not None and major >= int(need.group(1))


@pytest.mark.skipif(not _setuptools_new_enough(),
                    reason="installed setuptools older than [build-system] requires")
def test_f936_wheel_ships_the_data_without_warnings(tmp_path):
    """Build a wheel from the tracked files (no network: the installed
    setuptools, no isolated env) and check the data and the log."""
    files = tracked_files()
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list")
    src = tmp_path / "src"
    for rel in files:
        p = ROOT / rel
        if p.is_file():
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, src / rel)
    out = tmp_path / "dist"
    out.mkdir()
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; from setuptools import build_meta as b; "
         "print('WHEEL=' + b.build_wheel(sys.argv[1]))", str(out)],
        cwd=src, capture_output=True, text=True, check=False)
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, log[-3000:]
    absent = re.findall(r"Package '([^']+)' is absent from the", log)
    assert not absent, f"setuptools warns about: {absent}"
    wheel = out / re.search(r"WHEEL=(\S+)", proc.stdout).group(1)
    names = set(zipfile.ZipFile(wheel).namelist())
    expected = {f for f in files
                if f.startswith(("molechestra/cofactors/published/",
                                 "molechestra/templates/"))}
    assert expected, "nothing tracked under published/ or templates/"
    assert not expected - names, f"missing from the wheel: {sorted(expected - names)[:5]}"
    stray = sorted(n for n in names
                   if n.startswith(("tests/", "tools/"))
                   or any(n.startswith(f"molechestra/cofactors/{c}/")
                          for c in CACHE_DIRS))
    assert not stray, f"outside the package in the wheel: {stray[:5]}"
