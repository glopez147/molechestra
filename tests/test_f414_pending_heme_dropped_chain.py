"""F414: a pending heme has to go through the discarded-chain check too.

`_Detector.collect` and the `pending_mcpb` loop of `resolve_pending` both ask
`_discarded_chain` before adding a site: building one whose ligand lives in a
chain that `--chains` leaves out would declare a bond to a residue that is not
going to be in the system. The `pending_heme` loop did not ask, so EVERY heme c
-and the heme b that goes through MCPB- skipped the check, and the site was
built in silence.

The fixture is the site of 1HRC with its two thioethers moved to chain B, which
is the minimal case that reaches the `pending_heme` loop at all: the heme and
its axial ligands stay in chain A. Put the heme itself in the dropped chain and
`_heme_c` returns None at its own guard (`metalsites.py`, `if chains and k[0]
not in chains`), so nothing is ever appended to `pending_heme` and there is
nothing to test. (It is NOT `hemes_c_of_dropped_chains` that would catch it:
that one is F271 and runs AFTER `detect`, in `s01_separate`.)
"""
from __future__ import annotations

import copy
from pathlib import Path

from molechestra import metalsites as ms
from molechestra import pdbio

FIXTURE = Path(__file__).parent / "fixtures" / "hec_1hrc_site.pdb"

#: the two thioethers of 1HRC, with the Cys moved to chain B
COVALENT_CYS_IN_B = [
    {"chain1": "B", "res1": "CYS", "num1": 14, "atom1": "SG",
     "chain2": "A", "res2": "HEC", "num2": 105, "atom2": "CAB"},
    {"chain1": "B", "res1": "CYS", "num1": 17, "atom1": "SG",
     "chain2": "A", "res2": "HEC", "num2": 105, "atom2": "CAC"},
]


def _atoms_with_thioether_cys_in_chain_b():
    atoms = [copy.copy(a) for a in pdbio.iter_atoms(FIXTURE)]
    for a in atoms:
        if a.resname == "CYS" and a.resseq in (14, 17):
            a.chain = "B"
    return atoms


def _detect(chains):
    return ms.detect(_atoms_with_thioether_cys_in_chain_b(),
                     keep_ions=False, zn_water=None, heme_state="fe3-ls",
                     mcpb=True, covalent=COVALENT_CYS_IN_B, chains=chains)


def _heme_sites(sites):
    return [s for s in sites
            if any(r.get("resname") == "HEC" for r in s.residues)]


def test_a_pending_heme_whose_thioether_is_in_a_discarded_chain_is_not_built():
    """The case of F414: with --chains A the two Cys of the thioethers are in
    chain B, which is not going to be in the system."""
    sites, warnings = _detect({"A"})
    assert not _heme_sites(sites), (
        "the heme c was built with declared bonds to residues of chain B, "
        "which --chains A leaves out")
    assert any("chain" in w and "HEC" in w for w in warnings), (
        f"and it was not even said out loud; warnings: {warnings}")


def test_the_same_heme_IS_built_when_no_chain_is_discarded():
    """The guard must not eat the ordinary case: without --chains, and with
    both chains kept, the site is built exactly as before."""
    for chains in (None, {"A", "B"}):
        sites, _ = _detect(chains)
        assert len(_heme_sites(sites)) == 1, (
            f"with chains={chains} the heme c stopped being built")


def test_the_message_names_the_heme_and_the_reason():
    """Nothing silent: the warning has to say which residue and why, the same
    way the published-package route already says it."""
    _, warnings = _detect({"A"})
    said = [w for w in warnings if "HEC" in w]
    assert said, f"no warning names the heme; warnings: {warnings}"
    assert "--chains" in said[0], said[0]
