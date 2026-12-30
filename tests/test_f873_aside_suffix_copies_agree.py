"""F873: `ASIDE_SUFFIX` is written twice ON PURPOSE, and nothing checked that
the two copies still said the same thing.

`mcpb_worker.py` runs in ANOTHER interpreter (the one of the `molechestra-qm`
environment, which has Psi4) and is never imported from `molechestra`; its own
docstring says so. That is why `mcpb.py` repeats the constant instead of
importing it: importing it would drag the worker, and the Psi4 environment it
assumes, into the parent's process.

The two halves meet on disk: the worker writes the converged reference
orbitals of a calculation whose stability analysis did not finish as
`<orbitales><ASIDE_SUFFIX>`, and `mcpb.scf_reference` resumes from that file
by building the same name. If one of the two strings is ever edited alone,
nothing breaks loudly: the parent simply never finds the file, silently throws
away a converged SCF and runs the whole reference again - hours of QM.

So the copies are NOT merged (F873); this test is what keeps them equal.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molechestra import mcpb, mcpb_worker  # noqa: E402


def _literal(module: str, name: str):
    """The value the module ASSIGNS to `name`, read from the source.

    Read from the text and not from the imported module on purpose: it is the
    two written copies that have to agree, and a module that imported the
    other one would pass an `is` check while breaking the independence this
    duplication exists for."""
    tree = ast.parse((ROOT / "molechestra" / f"{module}.py").read_text(
        encoding="utf-8"))
    found = [ast.literal_eval(node.value)
             for node in ast.walk(tree)
             if isinstance(node, ast.Assign)
             for t in node.targets
             if isinstance(t, ast.Name) and t.id == name]
    assert len(found) == 1, f"{module}.py assigns {name} {len(found)} times"
    return found[0]


def test_f873_the_two_copies_of_aside_suffix_are_equal():
    assert mcpb.ASIDE_SUFFIX == mcpb_worker.ASIDE_SUFFIX
    assert _literal("mcpb", "ASIDE_SUFFIX") == \
        _literal("mcpb_worker", "ASIDE_SUFFIX")


def test_f873_both_are_written_literally_in_their_own_module():
    """Neither may become an import of the other: the worker must stay
    importable on its own in the Psi4 environment, and the parent must not
    import the worker."""
    assert _literal("mcpb", "ASIDE_SUFFIX") == mcpb.ASIDE_SUFFIX
    assert _literal("mcpb_worker", "ASIDE_SUFFIX") == mcpb_worker.ASIDE_SUFFIX
    parent = (ROOT / "molechestra" / "mcpb.py").read_text(encoding="utf-8")
    assert "from .mcpb_worker import" not in parent
    assert "import mcpb_worker" not in parent


def test_f873_the_suffix_still_names_a_numpy_file():
    """`mcpb.scf_reference` passes the name straight to `np.load`/`np.save`:
    a suffix that stopped being `.npy` would make the resume fail silently."""
    assert mcpb.ASIDE_SUFFIX.endswith(".npy")
    assert mcpb_worker.ASIDE_SUFFIX.endswith(".npy")
