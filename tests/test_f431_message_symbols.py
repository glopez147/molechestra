"""F431: a user-facing message that points at a module symbol must point at one
that EXISTS.

Three messages told the user to look at `covalent.SEGUNDO` to add a supported
second residue of a bicovalent cofactor. That table was renamed to
`covalent.SECOND` by the translation of the public version (F404) and the
messages were left behind, so they sent the reader to a name that is nowhere in
the package.

The test is generic on purpose: it reads every string literal of `molechestra/`,
picks out the `module.CONSTANT` references to modules of molechestra itself, and
demands that the attribute exists. It is the kind of rot nothing else catches,
because a message is never executed by the tests that matter.
"""
from __future__ import annotations

import ast
import importlib
import pathlib
import re

import pytest

PKG = pathlib.Path(__file__).resolve().parents[1] / "molechestra"

#: `module.NAME` with NAME in CAPS: a module-level constant or table. Lowercase
#: names are left out on purpose: they are also function calls written inside a
#: sentence, and a missing one is a NameError the moment the line runs.
_RE_REF = re.compile(r"\b([a-z][a-z0-9_]{2,})\.([A-Z][A-Z0-9_]{2,})\b")

#: words that are not molechestra modules even though they match the shape
_NOT_MODULES = {"self", "amber", "sander", "pmemd", "cpptraj"}


def _modules() -> set[str]:
    """Names of the modules of the package, including the subpackage ones."""
    return {p.stem for p in PKG.rglob("*.py") if p.stem != "__init__"}


def _string_literals(path: pathlib.Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append((node.lineno, node.value))
    return out


def _references() -> list[tuple[pathlib.Path, int, str, str]]:
    mods = _modules()
    found: list[tuple[pathlib.Path, int, str, str]] = []
    for path in sorted(PKG.rglob("*.py")):
        for lineno, text in _string_literals(path):
            for mod, name in _RE_REF.findall(text):
                if mod in _NOT_MODULES or mod not in mods:
                    continue
                found.append((path, lineno, mod, name))
    return found


def test_the_test_sees_something():
    """A guard: if the regex stops matching, the test below passes for the
    wrong reason."""
    assert _references(), (
        "no `module.CONSTANT` reference was found in any message of molechestra: "
        "the regex is no longer matching and this file is not testing "
        "anything")


def test_every_symbol_named_in_a_message_exists():
    missing = []
    for path, lineno, mod, name in _references():
        try:
            module = importlib.import_module(f"molechestra.{mod}")
        except ImportError:                      # pragma: no cover
            try:
                module = importlib.import_module(f"molechestra.analysis.{mod}")
            except ImportError:
                continue                         # not one of ours after all
        if not hasattr(module, name):
            missing.append(
                f"{path.relative_to(PKG.parent)}:{lineno} names "
                f"`{mod}.{name}`, which does not exist")
    assert not missing, (
        "a message sends the user to a symbol that is not there:\n  - "
        + "\n  - ".join(missing))


#: `molechestra <subcommand> --flag ...` written inside a message or a docstring
_RE_EXAMPLE = re.compile(
    r"molechestra\s+([a-z][a-z0-9-]*)((?:\s+--[a-z][a-z0-9-]*)+)")
_RE_FLAG = re.compile(r"--[a-z][a-z0-9-]*")


def _subcommand_flags() -> dict[str, set[str]]:
    from molechestra import cli
    parser = cli.build_parser()
    out: dict[str, set[str]] = {}
    for act in parser._actions:
        choices = getattr(act, "choices", None)
        if isinstance(choices, dict):
            for name, sub in choices.items():
                if hasattr(sub, "_actions"):
                    out[name] = {s for a in sub._actions
                                 for s in a.option_strings}
    return out


def test_every_command_line_example_is_one_the_parser_accepts():
    """F432: a `molechestra <subcommand> --flag` written in a message or a docstring
    has to be a command that really exists.

    Deliberately anchored on `molechestra ` and on a subcommand the parser knows:
    the package is full of flags of OTHER programs (packmol-memgen, Vina,
    pdb2pqr, conda, nvidia-smi) and of CSS variables, and a test that looked at
    every `--flag` would be noise. Anchored this way there is not one false
    positive over the whole package.
    """
    subs = _subcommand_flags()
    assert subs, "the parser exposes no subcommands: the test is not testing"
    broken = []
    for path in sorted(PKG.rglob("*.py")):
        for lineno, text in _string_literals(path):
            for sub, flags in _RE_EXAMPLE.findall(text):
                if sub not in subs:
                    continue
                for flag in _RE_FLAG.findall(flags):
                    if flag not in subs[sub]:
                        broken.append(
                            f"{path.relative_to(PKG.parent)}:{lineno} writes "
                            f"`molechestra {sub} {flag}`, and that subcommand has "
                            "no such option")
    assert not broken, (
        "a command line written in the code does not exist:\n  - "
        + "\n  - ".join(broken))


@pytest.mark.parametrize("attr", ["SECOND", "SECOND_SUPPORTED"])
def test_the_table_of_the_second_residue_is_called_second(attr):
    """The concrete case of F431, pinned so a rename does not silently undo
    it."""
    from molechestra import covalent
    assert hasattr(covalent, attr)
    assert not hasattr(covalent, "SEGUNDO")
