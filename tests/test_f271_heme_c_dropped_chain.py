"""F271: --chains A stopped over the hemes c of the dropped chain B (2CTH).

A heme c is bound by its two thioethers to Cys of its own chain: if that chain
is dropped, the heme goes with it. A loose cluster at an interface keeps
stopping the guard (review of F156); only the heme whose two Cys are in
dropped chains is let go.
"""
from __future__ import annotations

from pathlib import Path

from molechestra import pdbio
from molechestra.s01_separate import hemes_c_of_dropped_chains

FIXTURE = Path(__file__).parent / "fixtures" / "hec_1hrc_site.pdb"


def _chain_b():
    ats = list(pdbio.iter_atoms(FIXTURE))
    for a in ats:
        a.chain = "B"
    return ats


COV_B = [{"chain1": "B", "res1": "CYS", "num1": 14, "atom1": "SG",
          "chain2": "B", "res2": "HEC", "num2": 105, "atom2": "CAB"},
         {"chain1": "B", "res1": "CYS", "num1": 17, "atom1": "SG",
          "chain2": "B", "res2": "HEC", "num2": 105, "atom2": "CAC"}]


def test_f271_heme_c_of_a_dropped_chain_goes_with_it():
    out = hemes_c_of_dropped_chains(_chain_b(), {"A"}, COV_B)
    assert out == {("B", 105, "", "HEC")}


def test_f271_heme_c_bound_to_a_kept_chain_still_stops():
    cov = [dict(COV_B[0], chain1="A"), COV_B[1]]      # one Cys in chain A
    assert hemes_c_of_dropped_chains(_chain_b(), {"A"}, cov) == set()


def test_f271_without_chains_or_struct_conn_nothing_changes():
    assert hemes_c_of_dropped_chains(_chain_b(), None, COV_B) == set()
    assert hemes_c_of_dropped_chains(_chain_b(), {"A"}, []) == set()


def test_f271_axial_ligand_in_a_kept_chain_still_stops():
    """Review of F271: a domain-swapped His/Met of a kept chain on the Fe."""
    ats = _chain_b()
    for a in ats:
        if a.resname == "HIS" and a.resseq == 18:
            a.chain = "A"
    assert hemes_c_of_dropped_chains(ats, {"A"}, COV_B) == set()
