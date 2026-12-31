"""F893: the metadata PyPI shows was in Spanish.

`project.description` of `pyproject.toml` is the one-line summary `pip show`
prints and the subtitle of the package page on PyPI. It read
"Pipeline CLI generalizable de preparacion + MD de complejos
proteina-cofactor-ligando" while the public version is 100 % English, so the
first line anybody reads about the package was in another language than the
package.

Comments of the same file are also distributed: `pyproject.toml` goes in the
sdist, so whoever downloads it reads them.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"

#: words that only occur in Spanish. They are checked on the whole file and not
#: on the description alone, because the comments ship in the sdist too.
#: `generalizable` and `editable` are deliberately NOT here: they are spelled
#: the same in English and are the words the English text uses.
SPANISH_WORDS = (
    "preparacion", "complejos", "proteina", "dependencias",
    "pesadas", "instalan", "aqui", "instalable", "tiene", "niveles",
    "patrones", "instalacion", "estacion", "veia", "fijado",
    "reglas", "defecto", "menos", "estilos", "propios", "codigo",
    "errores", "candidatos", "endurecer", "despues", "linea", "locales",
    "tardios", "proposito", "entrada", "paquete",
)


def _text() -> str:
    if not PYPROJECT.exists():                       # pragma: no cover
        pytest.skip("not run from the repository root")
    return PYPROJECT.read_text(encoding="utf-8")


def _description(txt: str) -> str:
    m = re.search(r'^description\s*=\s*"(.*)"\s*$', txt, re.M)
    assert m, "project.description was not found"
    return m.group(1)


def test_f893_the_description_is_english():
    """What `pip show molechestra` prints and PyPI shows under the name."""
    d = _description(_text())
    assert d and d.isascii()
    low = d.lower()
    assert not [w for w in SPANISH_WORDS if w in low], d
    # it still says what the package is: the same three things as the title
    for token in ("protein", "cofactor", "ligand"):
        assert token in low, d


def test_f893_no_spanish_word_is_left_in_pyproject():
    """The comments travel in the sdist with the file."""
    low = _text().lower()
    # what `extend-exclude` holds are directory NAMES, not prose: a path is not
    # translated, so the Spanish one there is not a finding of this test
    low = low.replace("herramientas", "")
    found = sorted({w for w in SPANISH_WORDS if re.search(rf"\b{w}\b", low)})
    assert not found, f"Spanish words left in pyproject.toml: {found}"


def test_f893_the_file_still_parses_and_keeps_its_contents():
    """A translation must not touch what the file DECLARES."""
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads(_text())
    assert data["project"]["name"] == "molechestra"
    assert data["project"]["requires-python"] == ">=3.10"
    assert data["project"]["dependencies"] == ["numpy"]
    assert data["project"]["scripts"]["molechestra"] == "molechestra.cli:main"
    assert data["project"]["scripts"]["mch"] == "molechestra.cli:main"
    # Since F936 the packages are discovered instead of listed by hand, so
    # what the file declares is the discovery itself: where it looks, what it
    # takes in and what it leaves out (the git-ignored parameter cache).
    find = data["tool"]["setuptools"]["packages"]["find"]
    assert find["where"] == ["."]
    assert find["include"] == ["molechestra*"]
    assert find["namespaces"] is True
    assert "*__pycache__" in find["exclude"]
    assert data["tool"]["ruff"]["line-length"] == 120
    assert data["tool"]["ruff"]["target-version"] == "py310"
    assert data["tool"]["ruff"]["lint"]["select"] == ["E4", "E7", "E9", "F"]
    assert data["tool"]["ruff"]["lint"]["ignore"] == ["E741", "E743", "E731", "E402"]
