"""Splitting into subpackages must not break installation or traceability."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "molechestra"


def _subpackages():
    return sorted("molechestra." + p.parent.name for p in PKG.glob("*/__init__.py"))


def test_pyproject_declares_all_subpackages():
    """`packages` is an explicit list: a subpackage missing from it is not
    copied in a normal installation and the subcommand that uses it crashes."""
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    declared = set(re.findall(r'"(molechestra[\w.]*)"',
                                re.search(r"packages\s*=\s*\[(.*?)\]", txt,
                                          re.DOTALL).group(1)))
    missing = set(_subpackages()) - declared
    assert not missing, f"missing from pyproject.toml: {sorted(missing)}"


def test_code_fingerprint_includes_subpackages():
    from molechestra.envinfo import code_fingerprint
    files = code_fingerprint(PKG)["archivos"]
    assert "analysis/calculations.py" in files
    assert "s12_analyze.py" in files


def test_analysis_pieces_have_no_circular_imports():
    """Each module in analysis/ only uses those ABOVE it in this order (the
    map in the s12_analyze.py docstring)."""
    order = ["legacy_keys", "constants", "topology", "config", "fingerprint", "cpptraj", "calculations",
             "energy", "summary", "report"]
    for i, m in enumerate(order):
        tree = ast.parse((PKG / "analysis" / f"{m}.py").read_text(
            encoding="utf-8"))
        for n in tree.body:            # only top-level imports
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module:
                assert order.index(n.module) < i, \
                    f"{m} imports {n.module}, which is below it in the map"


def test_package_data_covers_all_published_parameters():
    """Every file in cofactors/published/ must match some package-data
    pattern: otherwise a NON-editable install is left without it (this happened
    with all of published/: the pattern was only 'cofactors/*')."""
    import fnmatch
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"\[tool\.setuptools\.package-data\](.*?)(\n\[|\Z)",
                       txt, re.DOTALL).group(1)
    patterns = re.findall(r'"([^"]+)"', block)
    unmatched = []
    for f in (PKG / "cofactors" / "published").rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(PKG).as_posix()
        # fnmatch lets '*' cross '/': the same number of levels is also required,
        # which is how setuptools interprets it
        if not any(fnmatch.fnmatch(rel, p) and rel.count("/") == p.count("/")
                   for p in patterns):
            unmatched.append(rel)
    assert not unmatched, f"outside package-data: {unmatched[:5]}"
