"""pdb2pqr_worker.py - runs pdb2pqr with the right N-terminal patch when the
chain starts with a PROLINE (F170).

THIS FILE IS NOT IMPORTED FROM molechestra TO RUN.
---------------------------------------------
It runs in a SEPARATE interpreter -the one in the shebang of `pdb2pqr30`-,
like `resp_worker.py`, and imports nothing from `molechestra`: it takes the same
arguments as `pdb2pqr30` and passes them on unchanged. `s02_protonate` calls it
ONLY when some chain of the input starts with a PRO that is missing its CD,
which is the only case that breaks.

WHAT IT FIXES, AND WHY THIS WAY
-------------------------------
`Biomolecule.assign_termini` of pdb2pqr 3.6.1 chooses the N-terminal patch by
counting the HEAVY neighbours of the N of the first residue
(biomolecule.py 489-527; it is called by `set_termini`, and also when a chain
is split at an internal OXT):

    if neutraln or len(heavy_n_bonds) > 1:
        self.apply_patch("NEUTRAL-NTERM", res0)   # 2 H on the N
    else:
        self.apply_patch("NTERM", res0)           # 3 H on the N

In a proline the N is in the ring and ALWAYS has two heavy neighbours (CA and
CD), so the intended branch is the first one. But if the CD **is not in the
input file** -a crystal with an incomplete side chain- the N has a single heavy
neighbour at that moment, falls into the `NTERM` branch and gets three H.
Later `add_hydrogens` rebuilds the missing CD, and when placing the third H on
an N that already has two heavy neighbours and no reference H,
`rebuild_tetrahedral` blows up with `AttributeError: 'NoneType' object has no
attribute 'coords'` (aa.py 230). It is a defect of pdb2pqr: the patch is chosen
before the missing heavy atoms are completed.

The workaround is the smallest possible one: when the chosen patch is `NTERM`
and the residue is a PRO, `NEUTRAL-NTERM` is used, which is **the branch
pdb2pqr itself takes when the same PRO is complete**. No state is invented:

  * `NEUTRAL-NTERM` adds two H to the N (PATCHES.xml) and renames the residue
    to `NEUTRAL-N*`. For a PRO that leaves an N with CA, CD and two H: four
    substituents, that is the ring **cation** -NH2(+)-, not a neutral amine.
    The name of the patch describes what it does to a normal amino acid
    (-NH2), not to a proline.
  * The force field confirms the charge: in pdb2pqr's `dat/AMBER.DAT` the unit
    `NPRO` has H2 and H3 on an N of type N3 and adds up to +1.0000 (there is no
    `NEUTRAL-NPRO`). It is the same `NPRO` unit tleap maps a first PRO residue
    to with ff14SB.

That is: with a complete PRO and with an incomplete PRO the same residue, the
same set of H and the same charge are obtained. On any residue that is not PRO
the wrapper changes nothing.

HOW SURE THE +1 IS (uncertainty, PROJECT §2)
--------------------------------------------
That +1 is the state the stack can build, not a measurement. With
`--ff=AMBER` pdb2pqr NEVER neutralises the N-terminus by pKa (it only warns,
biomolecule.py 803-820) and ff14SB only has the `NPRO` unit, charged: there is
no way of asking for the neutral end along this route. What the numbers say:
PROPKA predicts pKa 7.81 for the N-terminus of 1UOU, but its MODEL value is
8.00 (`propka.cfg: model_pkas N+ 8.00`), measured on ALANINE pentapeptides
(Thurlkill RL et al., Protein Sci 2006;15:1214-1218, doi:10.1110/ps.051840806,
alpha-amino 8.00 +/- 0.03); PROPKA has no value of its own for proline, so
applying it to a secondary amine is an extrapolation. With that 7.81 and the
working pH of 7.4 the protonated fraction is 1/(1+10^(7.40-7.81)) = 0.72, that
is ~72 % cation / ~28 % neutral: the cation is the majority species, and since
a secondary amine is more basic than its primary analogue, the error of the
extrapolation pushes towards MORE protonation, not less.
"""

from __future__ import annotations

import sys

#: what `set_termini` chooses when it does NOT see the second heavy atom of the
#: ring
_NTERM = "NTERM"
#: the branch it chooses when the PRO is complete (2 H: the ring cation)
_NEUTRAL_NTERM = "NEUTRAL-NTERM"


def n_terminal_patch(patchname: str, resname: str) -> str:
    """The patch that `resname` gets at the N-terminus (F170).

    Pure function, without pdb2pqr: `NTERM` on a PRO becomes `NEUTRAL-NTERM`
    (= the NPRO unit, with two H on the ring N and charge +1). Any other
    combination is returned unchanged."""
    if patchname == _NTERM and str(resname).strip().upper() == "PRO":
        return _NEUTRAL_NTERM
    return patchname


def _install_patch() -> None:
    """Wraps `Biomolecule.apply_patch` with `n_terminal_patch`."""
    from pdb2pqr import biomolecule

    original = biomolecule.Biomolecule.apply_patch

    def apply_patch(self, patchname, residue):
        new_patch = n_terminal_patch(patchname, getattr(residue, "name", ""))
        if new_patch != patchname:
            sys.stderr.write(
                f"[molechestra/F170] {residue}: the N-terminus was getting the "
                f"{patchname} patch (3 H) because its CD is missing from the "
                f"input; {new_patch} is used instead, the pdb2pqr branch for a "
                "complete PRO (NPRO unit: 2 H on the ring N, charge +1).\n")
        return original(self, new_patch, residue)

    biomolecule.Biomolecule.apply_patch = apply_patch


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        _install_patch()
        from pdb2pqr.main import main as pdb2pqr_main
    except ImportError as e:
        sys.stderr.write(
            f"[molechestra/F170] this interpreter ({sys.executable}) cannot "
            f"import pdb2pqr: {e}\n  The proline N-terminus wrapper runs with "
            "the interpreter in the shebang of pdb2pqr30. If pdb2pqr lives in "
            "another environment, activate it before running molechestra.\n")
        return 2
    sys.argv = ["pdb2pqr30"] + argv
    return pdb2pqr_main()


if __name__ == "__main__":        # pragma: no cover - entry point
    sys.exit(main())
