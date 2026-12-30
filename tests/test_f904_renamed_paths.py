"""F904: two renames left behind names that no longer resolve to anything in
the tree, one of them in configuration that therefore stopped working.

`[tool.ruff] extend-exclude` of `pyproject.toml` named `herramientas`. That
directory was renamed to `tools` by the translation of F855, so the exclusion
has excluded nothing since: `ruff check .` has been linting the 93 scripts
under `tools/` while the configuration said it was not. Dead configuration that
*looks* live is worse than none, because the next person reads it and believes
it.

The module map of `README.md` and `README_ES.md` kept two Spanish file names
from the same rename: `geometria.py` (today `geometry.py`) and `enlaces.py`
(today `bonds.py`). A reader following the map to either one finds nothing.

One cause, one test: a name that stands for a path has to resolve to a path.
Nothing here is a count or a claim about science - it is checked against the
filesystem, so it cannot drift.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PYPROJECT = REPO / "pyproject.toml"
README_SECTION = "metalsites.py"           # a line that is certainly in the map


def _pyproject() -> str:
    if not PYPROJECT.exists():                         # pragma: no cover
        pytest.skip("not run from the repository root")
    return PYPROJECT.read_text(encoding="utf-8")


def _ruff_exclusions() -> list[str]:
    """The entries of `[tool.ruff] extend-exclude`, read as text: the version
    of Python this suite has to run on (3.10) has no `tomllib`, and the repo
    does not depend on `tomli`."""
    text = _pyproject()
    start = text.index("[tool.ruff]")
    section = text[start:]
    end = section.find("\n[", 1)
    if end != -1:
        section = section[:end]
    m = re.search(r"^extend-exclude\s*=\s*\[(.*?)\]", section, re.M | re.S)
    if not m:
        return []
    return re.findall(r"[\"']([^\"']+)[\"']", m.group(1))


def test_f904_every_ruff_exclusion_names_something_that_exists():
    """The defect itself. An exclusion that matches nothing is not harmless:
    it hides from the reader that the directory it meant IS being linted."""
    missing = [e for e in _ruff_exclusions() if not (REPO / e).exists()]
    assert not missing, (
        f"[tool.ruff] extend-exclude names paths that are not in the tree: "
        f"{missing}. Either the directory was renamed and the entry has to "
        f"follow it, or the entry is dead and has to go")


def test_f904_the_old_name_of_the_tools_directory_is_not_an_exclusion():
    """Word for word, so the rename cannot come back by copy and paste. It is
    the VALUES that are checked, not the file: the comment above them names
    `herramientas` on purpose, to say why the entry is gone."""
    assert "herramientas" not in _ruff_exclusions()
    assert (REPO / "tools").is_dir()
    assert not (REPO / "herramientas").exists()


@pytest.mark.parametrize("doc", ["README.md", "README_ES.md"])
def test_f904_the_module_map_names_modules_that_are_in_the_tree(doc):
    """Every `*.py` the README names has to exist somewhere in the checkout.
    `geometria.py` and `enlaces.py` did not, and the map is the first thing a
    contributor reads."""
    path = REPO / doc
    if not path.exists():                              # pragma: no cover
        pytest.skip(f"{doc} is not in the checkout")
    text = path.read_text(encoding="utf-8")
    assert README_SECTION in text, f"{doc}: the module map is no longer there"
    named = set(re.findall(r"\b([a-z_][a-z0-9_]*\.py)\b", text))
    assert len(named) > 20, f"{doc}: only {len(named)} modules named; the map broke"
    on_disk = {p.name for d in ("molechestra", "tools", "tests")
               for p in (REPO / d).rglob("*.py")}
    missing = sorted(n for n in named if n not in on_disk)
    assert not missing, f"{doc} names modules that are not in the tree: {missing}"
