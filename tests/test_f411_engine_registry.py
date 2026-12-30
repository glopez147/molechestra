"""F411: the capabilities of each docking engine were 22 string comparisons
spread over 8 files (`dp.engine == "vina-gpu"`, `!= "vina-cpu"`...).

Each of those comparisons is really a question about a CAPABILITY: does
--exhaustiveness apply, does it take flexible residues, does it take more than
one ligand, does it go through the python API or through a binary, does it take
the GPU. Asking the engine's NAME instead of its capability is what makes
adding a third engine mean finding 22 places, and what lets two of them answer
differently about the same thing.

The registry declares them as data, with the source of each one.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from molechestra import dockengines

SRC = Path(__file__).resolve().parents[1] / "molechestra"


def test_f411_every_engine_is_in_the_registry():
    """`ENGINES` and the registry cannot disagree: one source."""
    assert set(dockengines.ENGINES) == set(dockengines.REGISTRY)
    assert dockengines.DEFAULT_ENGINE in dockengines.REGISTRY
    for name, eng in dockengines.REGISTRY.items():
        assert eng.name == name
        assert eng.note, f"{name} without a note for --help"
        assert eng.source, f"{name} without a source for its capabilities"


def test_f411_the_capabilities_are_the_measured_ones():
    """What the project has written down, each one with its source:

    * the GPU binary does NOT read `exhaustiveness` (the option is commented
      out in its main.cpp and num_tasks stays at 1; F221),
    * it takes ONE --ligand and has no option for a flexible receptor, which
      only exist in the python API of Vina 1.2.7,
    * the CPU engine does not take the GPU device.
    """
    cpu = dockengines.engine("vina-cpu")
    assert (cpu.exhaustiveness, cpu.flex_residues, cpu.multi_ligand) == \
        (True, True, True)
    assert cpu.python_api is True and cpu.gpu is False

    gpu = dockengines.engine("vina-gpu")
    assert (gpu.exhaustiveness, gpu.flex_residues, gpu.multi_ligand) == \
        (False, False, False)
    assert gpu.python_api is False and gpu.gpu is True


def test_f411_an_unknown_engine_is_an_error_and_not_a_default():
    """Answering "it does not support it" for an engine nobody knows would
    silently turn off the checks."""
    with pytest.raises(KeyError):
        dockengines.engine("vina-quantum")


def test_f411_supports_asks_the_registry():
    assert dockengines.supports("vina-cpu", "flex_residues") is True
    assert dockengines.supports("vina-gpu", "flex_residues") is False
    # and a capability that does not exist is a mistake in the caller, not a
    # silent False
    with pytest.raises(AttributeError):
        dockengines.supports("vina-cpu", "teleportation")


#: where asking for the NAME of the engine is still legitimate: the citation of
#: the paper, the help text and the registry itself.
_ALLOWED = {"methods.py", "dockengines.py"}


def test_f411_nobody_outside_the_registry_compares_the_engine_by_name():
    """The regression this stops: a new engine (or a new capability) whose
    answer has to be found in 22 places, two of which answer differently."""
    bad = []
    pat = re.compile(r'(==|!=)\s*"vina-(cpu|gpu)"')
    for f in sorted(SRC.rglob("*.py")):
        if f.name in _ALLOWED:
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                bad.append(f"{f.name}:{n}: {line.strip()}")
    assert not bad, "ask the registry (dockengines.supports):\n" + "\n".join(bad)


def test_f411_the_gui_rules_come_from_the_registry():
    """F387: the GUI enables/disables each option by engine. Those rules have
    to READ the capabilities, not repeat them: if they repeat them, the window
    and the CLI can disagree about the same flag."""
    from molechestra import gui

    src = Path(gui.__file__).read_text(encoding="utf-8")
    assert "dockengines.supports" in src or "supports(" in src
    assert not re.search(r'_engine\(v\)\s*(==|!=)\s*"vina', src)
