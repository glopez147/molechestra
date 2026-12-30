"""F910: the input molechestra writes for pymemembed carried AMBER residue names.

`orient_with_memembed` copied `complex_tleap.pdb` as `memembedin.pdb`, with
the names the protonation and the bonded metal sites leave (HID, HIE, HIP,
CYX, CYM, ASH, GLH, LYN, the ZAFF units). pymemembed (AmberTools 26,
`packmol_memgen/lib/pymemembed/pdb.py`) keeps in its potential only the
residues of its `RESIDUE_MAP`, the 20 canonical names (`if res_name not in
RESIDUE_MAP: continue`), so every renamed residue was dropped from the
orientation without a word. The same defect PPM3 had (F793); the fix gives
memembed the same parent names. Only the orienter's input is renamed; the
system keeps its AMBER names.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from molechestra import membrane_orient as mo  # noqa: E402
from test_f793_ppm3_resnames import (  # noqa: E402
    AMBER, PARENT, _complex, _resnames)

#: pymemembed's RESIDUE_MAP (AmberTools 26, lib/pymemembed/pdb.py)
CANONICAL = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
             "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP",
             "TYR", "VAL"}


def _echo_memembed(seen: dict):
    """A runner that records the input and writes what the worker writes:
    the heavy ATOM records moved by +10 A in z, its log and the JSON."""
    def run(workdir, inp, *, n_ter, seed):
        text = inp.read_text()
        seen["input"] = text
        rows = []
        for ln in text.splitlines():
            if not ln.startswith("ATOM") or ln[12:16].strip().startswith("H"):
                continue
            z = float(ln[46:54]) + 10.0
            rows.append(f"{ln[:46]}{z:8.3f}{ln[54:66]}\n")
        stem = inp.stem + n_ter
        (workdir / f"{stem}_EMBED_ligs.pdb").write_text("".join(rows))
        (workdir / f"{stem}_memembed.log").write_text(
            "  Final energy: 1.0\n")
        (workdir / mo.MEMEMBED_JSON).write_text(
            '{"seed": %d, "threads": 1, "energy": 1.0}' % seed)
    return run


def test_f910_memembed_input_uses_canonical_residue_names(tmp_path):
    _complex(tmp_path / "complex_tleap.pdb")
    seen = {}
    out, info = mo.orient_with_memembed(tmp_path / "complex_tleap.pdb",
                                        tmp_path, runner=_echo_memembed(seen))
    protein = [r for r in _resnames(seen["input"], record=("ATOM",))
               if r != "NME"]
    assert protein == PARENT
    assert set(protein) <= CANONICAL
    # the system keeps its AMBER names, and all of it is moved
    assert _resnames(out.read_text()) == AMBER + ["NME", "LIG"]
    assert info["atoms_matched"] == len(AMBER) * 3 + 1
    assert info["fit_rmsd"] < 0.01
    assert info["memembed_renamed"] == {"ASH": 1, "CYM": 1, "CYX": 1,
                                        "GLH": 1, "HID": 1, "HIE": 1,
                                        "HIP": 1, "LYN": 1}
    # what pymemembed leaves out of its potential is said, not hidden
    assert info["memembed_unknown_residues"] == ["NME"]


def test_f910_zaff_units_reach_memembed_as_their_parent():
    """The ZAFF ligand units go to a canonical parent too (same table as
    PPM3, F793): nothing the bonded Zn site renames is dropped."""
    zaff = {k: v for k, v in mo.PARENT_RESNAME.items()
            if k not in AMBER}
    assert zaff and set(zaff.values()) <= CANONICAL
