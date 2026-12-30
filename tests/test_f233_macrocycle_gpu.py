"""F233: a ring that Meeko opens cannot be docked with Vina-GPU 2.1.

Found by the Astex redocking with the GPU engine (the lab server, RTX 2080
SUPER, 2026-11-20): of the 84 systems, **1MZC and 1U4D** failed with
`exit code 1` and "No valid ligands in the input directory". The real reason
only showed with
`--verbose`, in a DEBUG line of the binary:

    Parse error on line 27 in file ".../lig.pdbqt": ATOM syntax incorrect:
    "CG0" is not a valid AutoDock type.

Meeko OPENS rings so it can sample them and marks the ends with GLUE atoms
(`G0`/`CG0`); the ring is kept closed by an attractive potential between those
pairs during the whole search. The trigger is **not "macrocycle"** in the
chemical sense (>= 12 atoms) but Meeko's `min_ring_size`, 7 by default.
Measured with meeko 0.7.1 (own check, the lab server 2026-11-20):

    cyclohexanol (ring 6)            glue=[]
    cycloheptanol (ring 7)           glue=['CG0', 'G0']
    cyclooctane (ring 8)             glue=['CG0', 'G0']
    diazepam (benzodiazepine, 7)     glue=['CG0', 'G0']
    paracetamol (aromatic)           glue=[]

so a benzodiazepine already qualifies. Vina CPU 1.2.7 understands them;
Vina-GPU 2.1 does not have them in its type table (`grep -rn CG0` on its code
returns nothing). It failed late (after preparing receptor and ligand, once
per run) and without saying why, against the invariant of failing early and
with instructions.

Pure Python: neither a GPU nor the binary is needed.
"""
from __future__ import annotations

import pytest

from molechestra import dockengines
from molechestra.errors import PreflightError

#: lines copied from the real lig.pdbqt of 1MZC (redock_pb25_gpu, the lab server)
MACROCYCLE = """\
REMARK  Name = UNL
ATOM      1  C   UNL     1      -4.219   1.004  -1.303  1.00  0.00     0.015 C
ATOM     12  C   UNL     1      -5.662   0.373  -0.610  1.00  0.00     0.022 CG0
ATOM     13  G   UNL     1      -5.269   0.841   0.777  1.00  0.00     0.000 G0
ATOM     18  C   UNL     1      -5.269   0.841   0.777  1.00  0.00     0.119 CG0
ATOM     19  G   UNL     1      -5.662   0.373  -0.610  1.00  0.00     0.000 G0
"""

#: a normal ligand: no glue type
NORMAL = """\
REMARK  Name = UNL
ATOM      1  C   UNL     1      -4.219   1.004  -1.303  1.00  0.00     0.015 C
ATOM      2  N   UNL     1      -3.000   0.500  -1.000  1.00  0.00    -0.350 NA
ATOM      3  O   UNL     1      -2.100   1.200  -0.500  1.00  0.00    -0.270 OA
"""


def test_f233_glue_types_are_recognised():
    assert dockengines.glued_types(MACROCYCLE) == ["CG0", "G0"]
    assert dockengines.glued_types(NORMAL) == []


def test_f233_a_macrocycle_aborts_before_invoking_the_binary(tmp_path):
    lig = tmp_path / "lig.pdbqt"
    lig.write_text(MACROCYCLE, encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        dockengines.check_gpu_ligand(lig)
    msg = str(e.value)
    # the reason, in the user's terms and not the parser's
    assert "ring" in msg
    assert "benzodiazepine" in msg      # the real scope, not "macrocycle"
    assert "CG0" in msg
    # and the two real ways out
    assert "vina-cpu" in msg
    assert "--rigid_macrocycles" in msg


def test_f233_a_normal_ligand_is_not_bothered(tmp_path):
    lig = tmp_path / "lig.pdbqt"
    lig.write_text(NORMAL, encoding="utf-8")
    assert dockengines.check_gpu_ligand(lig) is None


def test_f233_gpu_docking_checks_the_ligand(tmp_path, monkeypatch):
    """The guard has to be on the path that runs, not just standing alone."""
    lig = tmp_path / "lig.pdbqt"
    lig.write_text(MACROCYCLE, encoding="utf-8")
    exe = tmp_path / "AutoDock-Vina-GPU-2-1"
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "OpenCL").mkdir()

    class _DP:
        gpu_bin = str(exe)
        gpu_thread = 8000
        gpu_search_depth = None
        gpu_box_limit = None
        num_modes = 20

    monkeypatch.setattr(dockengines, "gpu_kernel_dir", lambda b: tmp_path)
    monkeypatch.setattr(dockengines, "check_gpu_params",
                        lambda *a, **k: None)

    def must_not_run(*a, **k):
        raise AssertionError("the binary was invoked with a macrocycle")

    monkeypatch.setattr("molechestra.shell.run_script", must_not_run)
    with pytest.raises(PreflightError, match="ring"):
        dockengines.dock_one_gpu(
            str(tmp_path / "rec.pdbqt"), str(lig), [0.0, 0.0, 0.0],
            [20, 20, 20], _DP(), 42, tmp_path / "out.pdbqt", tmp_path)


# --------------------------------------------------------------------------- #
# Scientific review of 2026-11-20: the holes in the first detection          #
# --------------------------------------------------------------------------- #
def test_f233_also_with_hetatm_and_a_two_digit_index():
    """The first version used a regex with `.{72,}` on the line: with HETATM
    (6 chars) the group fell one column further right and detected NOTHING,
    and `C?G\d` did not see a two-digit index. Reading by fixed column (the
    PDBQT type starts at 78) closes both."""
    hetatm = MACROCYCLE.replace("ATOM     12", "HETATM   12")
    assert "CG0" in dockengines.glued_types(hetatm)
    two_digits = MACROCYCLE.replace(" CG0", " CG10").replace(" G0", " G10")
    assert dockengines.glued_types(two_digits) == ["CG10", "G10"]


def test_f233_an_atom_name_CG1_is_not_a_glue_type():
    """CG1/CG2 are Val and Ile atom names, in columns 13-16. The AutoDock type
    is ANOTHER column: mixing them up would abort a good docking."""
    line = ("ATOM      5  CG1 VAL A   1      -4.219   1.004  -1.303  "
             "1.00  0.00     0.015 C\n")
    assert dockengines.glued_types(line) == []


def test_f233_a_missing_ligand_is_reported_as_such_not_as_the_binary_error(
        tmp_path):
    """The guard swallowed the OSError and returned silently: the binary died
    with the same 'No valid ligands' F233 came to kill."""
    with pytest.raises(PreflightError) as e:
        dockengines.check_gpu_ligand(tmp_path / "no_esta.pdbqt")
    assert "ligprep" in str(e.value)
