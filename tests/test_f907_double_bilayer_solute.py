"""F907: a duplicated solute would reach the MD without its declared bonds.

`packmol-memgen` duplicates the solute when it is asked for a double bilayer
with a single `--pdb`. In `main.py` of AmberTools 26 (packmol_memgen 2026.3.25)
there are two ways in: `--double` does `self.pdb = self.pdb*2` (line 953) and
`--double_span` does `self.pdb.append("None")` (line 514) and writes the second
`PROT<n>.pdb` from the same structure, translated (lines 1159-1163). The
`packmol.inp` then carries one block per bilayer (lines 1521-1529):

    structure PROT<n>.pdb
      number 1
      fixed 0. 0. <z_offset> 0. 0. 0.
      radius <prot_rad>
    end structure

Both blocks live in the same `content_prot` string and that string goes into
the file before the lipids and the water
(`self.contents = content_header+content_prot+content_lipid+...`, line 2074),
so in the packed PDB the two copies of the solute are CONTIGUOUS and the second
one starts right where the first ends.

That is the double bilayer of computational electrophysiology (F669), which
molechestra does not expose. The hole these tests pin is the one that would be there
the day it is exposed:

  * `bonds.py` emits `bond mol.N.ATOM` with N counted from 1 over `complex.pdb`,
    i.e. over ONE copy. The second copy would be built without its disulfide
    bridges, without the covalent bond of the cofactor and without its metal
    sites, with no error and no warning: half the system wrongly parameterised.

  * `membrane.check_solute_order`, the guard that exists for exactly this, did
    not see it: it compared only the PREFIX of the packed PDB
    (`residue_sequence(packed, limit=len(expected))`) and the first copy IS that
    prefix. That `limit` parameter is gone, so the shortcut is not there for
    the next caller.
"""
from __future__ import annotations

import pytest

from molechestra import bonds, membrane, pdbio
from molechestra.errors import PreflightError

#: the solute as molechestra builds it: protein + cofactor + docked ligand, with a
#: disulfide bridge between the two CYX.
SOLUTE = [("ALA", "A", 1, "CA"), ("CYX", "A", 2, "SG"),
          ("GLY", "A", 3, "CA"), ("CYX", "A", 4, "SG"),
          ("NDP", "A", 901, "C1"), ("LIG", "L", 1, "C1")]

DISULFIDE = {"tipo": "disulfuro",
             "a": {"chain": "A", "resseq": 2, "icode": "", "resname": "CYX",
                   "atom": "SG"},
             "b": {"chain": "A", "resseq": 4, "icode": "", "resname": "CYX",
                   "atom": "SG"},
             "dist": 2.03}


def _line(serial, name, resname, chain, resseq, z=0.0):
    at = pdbio.Atom("ATOM", serial, name, resname, chain, resseq,
                    0.0, 0.0, z, name[:1])
    return pdbio.format_atom(at, serial=serial)


def _write(path, lines):
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    return path


def _complex(tmp_path):
    lines, serial = [], 0
    for resname, chain, resseq, atom in SOLUTE:
        serial += 1
        lines.append(_line(serial, atom, resname, chain, resseq))
    return _write(tmp_path / "complex.pdb", lines)


def _copy(chains, start_serial, z):
    """The solute as packmol-memgen writes it: renumbered from 1 and with the
    chain letters it hands out (`MembraneParams(..., chain=..., renumber=True)`
    plus `chain_nr += chains`), which is why the second copy does not repeat the
    chain of the first."""
    out, serial, n = [], start_serial, 0
    for i, (resname, _, _, atom) in enumerate(SOLUTE, start=1):
        serial += 1
        n += 1
        out.append(_line(serial, atom, resname, chains[min(i - 1, 2)], n, z=z))
    return out


def _lipids_and_water(start_serial):
    """A couple of POPC (PC head + PA and OL tails, Lipid21) and a water."""
    out, serial = [], start_serial
    for res in (("PC", "P31"), ("PA", "C12"), ("OL", "C12"),
                ("PC", "P31"), ("PA", "C12"), ("OL", "C12"), ("WAT", "O")):
        serial += 1
        out.append(_line(serial, res[1], res[0], "M", serial, z=20.0))
    return out


def _packed_double(tmp_path):
    """What packmol-memgen would write with `--double` and a single `--pdb`:
    the two copies first and contiguous, then the lipids and the water."""
    lines = _copy(["A", "A", "B"], 0, z=0.0)
    lines += _copy(["C", "C", "D"], len(lines), z=81.0)
    lines += _lipids_and_water(len(lines))
    return _write(tmp_path / "bilayer.pdb", lines)


def _packed_single(tmp_path):
    lines = _copy(["A", "A", "B"], 0, z=0.0)
    lines += _lipids_and_water(len(lines))
    return _write(tmp_path / "bilayer.pdb", lines)


# =========================================================================== #
# What would reach the MD: the second copy without a single declared bond     #
# (characterisation: `bonds.py` cannot see the packed file, so this is the    #
# behaviour the guard of `membrane.py` has to stop, not something it fixes)   #
# =========================================================================== #
def test_f907_the_second_copy_of_the_solute_gets_no_declared_bonds(tmp_path):
    cx = _complex(tmp_path)
    packed = _packed_double(tmp_path)

    emitted = bonds.commands(bonds.resolve([DISULFIDE], cx))
    assert emitted == ["bond mol.2.SG mol.4.SG"]

    # where the sulphurs of the SECOND copy really are in what tleap loads
    idx = bonds.tleap_indices(packed)
    second = [i for (_, _, _, rn), i in idx.items() if rn == "CYX"]
    assert sorted(second) == [2, 4, 8, 10]       # copy 1 at 2 and 4, copy 2 at 8 and 10
    assert not any(f"mol.{n}." in c for n in (8, 10) for c in emitted)


# =========================================================================== #
# The guard has to count the copies and say where each one starts             #
# =========================================================================== #
def test_f907_solute_copies_reports_the_start_of_every_copy(tmp_path):
    cx = _complex(tmp_path)
    assert membrane.solute_copies(cx, _packed_double(tmp_path)) == [0, len(SOLUTE)]


def test_f907_solute_copies_finds_a_copy_that_is_not_contiguous(tmp_path):
    """The contiguity is packmol-memgen's doing today (one `content_prot`), not
    something to rely on: the count is by scanning."""
    cx = _complex(tmp_path)
    lines = _copy(["A", "A", "B"], 0, z=0.0)
    lines += _lipids_and_water(len(lines))
    lines += _copy(["C", "C", "D"], len(lines), z=81.0)
    packed = _write(tmp_path / "bilayer.pdb", lines)
    assert membrane.solute_copies(cx, packed) == [0, len(SOLUTE) + 7]


def test_f907_a_single_solute_is_one_copy(tmp_path):
    cx = _complex(tmp_path)
    assert membrane.solute_copies(cx, _packed_single(tmp_path)) == [0]


def test_f907_a_duplicated_solute_stops_the_build(tmp_path):
    cx = _complex(tmp_path)
    packed = _packed_double(tmp_path)
    with pytest.raises(PreflightError) as e:
        membrane.check_solute_order(cx, packed)
    msg = str(e.value)
    assert "2 copies" in msg
    assert "bond mol.N" in msg                  # says WHY it is not harmless
    assert "F907" in msg


def test_f907_a_single_solute_still_passes(tmp_path):
    cx = _complex(tmp_path)
    assert membrane.check_solute_order(cx, _packed_single(tmp_path)) == len(SOLUTE)
