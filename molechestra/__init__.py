"""molechestra - generalisable CLI pipeline for protein-cofactor-ligand preparation + MD.

Orchestrates external tools (gemmi, pdb2pqr, RDKit, AutoDock Vina, Meeko,
OpenBabel, fpocket, AmberTools 26) via subprocess to produce, reproducibly,
solvated prmtop/inpcrd + MD inputs, starting from a protein+cofactor
structure and one or more ligands (SMILES).

The state between stages is files on disk; each stage is a subcommand and
can be re-run or inspected on its own. See README.md and
Protocolo_pipeline_MD_generalizable.docx (ground truth).
"""

__version__ = "0.1.0"

# Canonical order of the 11 stages (subcommand names).
STAGES = [
    "separate",
    "protonate",
    "ligprep",
    "recprep",
    "dock",
    "param",
    "placepose",
    "assemble",
    "tleap",
    "validate",
    "md-inputs",
]

# 'run' (the MD execution stage) is not part of the 'all' preparation chain;
# it is invoked separately on systems that are already prepared.
