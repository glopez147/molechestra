"""F270: `validate` let through a bond of 0.000 A.

Found by the scientific review of the heme c (2026-11-23): a .mol2 unit with
every coordinate at zero made tleap put the H and HA of two residues exactly
on top of their N and CA. `_stretched_bonds` only looks at the upper limit and
`geometry.overlaps` skips the 1-2 pairs, so the system came out 'OK'.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pmd = pytest.importorskip("parmed")

FIX = Path(__file__).parent / "fixtures"


def test_f270_a_bond_of_zero_length_is_reported(tmp_path):
    from molechestra.s10_validate import _collapsed_bonds
    st = pmd.load_file(str(FIX / "restraints_peptide.prmtop"),
                       str(FIX / "restraints_peptide.inpcrd"))
    assert _collapsed_bonds(FIX / "restraints_peptide.prmtop",
                            FIX / "restraints_peptide.inpcrd") == []
    b = next(b for b in st.bonds if "H" in (b.atom1.element_name,
                                            b.atom2.element_name))
    h, x = ((b.atom1, b.atom2) if b.atom1.element_name == "H"
            else (b.atom2, b.atom1))
    h.xx, h.xy, h.xz = x.xx, x.xy, x.xz
    crd = tmp_path / "collapsed.inpcrd"
    st.save(str(crd), format="rst7")
    out = _collapsed_bonds(FIX / "restraints_peptide.prmtop", crd)
    assert len(out) == 1 and out[0]["dist"] == 0.0
    assert h.name in out[0]["a"] + out[0]["b"]


def test_f270_without_a_readable_topology_is_not_checked(tmp_path):
    """F354: None (not verified, F104), no longer [] ("there are none")."""
    from molechestra.s10_validate import _collapsed_bonds
    assert _collapsed_bonds(tmp_path / "no.prmtop", tmp_path / "no.rst7") is None
