"""analysis/constants.py

Shared constants: which analyses there are, what counts as solvent, default
thresholds.
"""

from __future__ import annotations

from ..resnames import ANALYSIS_IONS, BOX_WATER
from ..defaults import value

#: available analyses, in the order it is best to run them
ANALYSES = ("rmsd", "rmsf", "pca", "cluster", "dist", "hbonds", "contacts")

#: analyses that do NOT go into 'all' and have to be asked for by name. MM/GBSA
#: is here on purpose: it is expensive (it runs sander on every frame) and,
#: above all, it is the easiest method in the field to quote wrongly, so it is
#: asked for deliberately. 'natcontacts' too: it needs the residue groups
#: (--nc-groups) and there is no default that makes sense for any system.
EXTRA = ("mmgbsa", "natcontacts")

#: analyses that measure ONE ligand: with more than one molecule in the site,
#: which one the number is about is a question molechestra does not answer on its
#: own (F420, --analyze-ligand). The rest (rmsd, rmsf, pca, cluster,
#: natcontacts) either give one series per ligand already or do not look at the
#: ligand at all.
SINGLE_LIGAND_ANALYSES = ("dist", "hbonds", "contacts", "mmgbsa")

#: default cut-off of the cpptraj nativecontacts action ("distance cut-off
#: (7.0 Ang. default)", `help nativecontacts`, cpptraj V7.6.2 of AmberTools 26).
#: molechestra does NOT use it as a default: between heavy atoms and with sequence
#: neighbours, 7 A mostly counts trivial contacts that are never lost and
#: leaves Q stuck at 1 (scientific review of natcontacts). The cut-off is
#: required with --nc-distance; this constant is only named in the error
#: message.
NC_DISTANCE_CPPTRAJ = 7.0

#: cut-off (A) between heavy atoms that defines a CONTACT of the ligand with a
#: residue. It is the one the `contacts` analysis has always used ("Residues in
#: contact with the ligand (< 4.5 A)", MANUAL), and the equilibration site
#: check of F461 reuses it: a second cut-off would be a second definition of
#: contact. It is the project's own criterion and NO bibliographic source is
#: claimed for it (same family as SITE_RADIUS below).
#:
#: F461 compares a RATIO measured with this same cut-off at both ends, which
#: makes the verdict insensitive to the exact value WHILE the ratio sits in
#: the middle. It is NOT insensitive in the regime where F461 fires: with the
#: N of a real pocket (10 residue pairs in the 5G6R run, `contacts`), keeping
#: <= 10 % means "at most one residue", and a ligand one water layer out
#: (every heavy atom at 4.6-5.5 A) comes out `left` at 4.5 A and `in_site` at
#: 5.0 A. There the cut-off IS the criterion (scientific review 2026-11-28).
LIG_CONTACT_DISTANCE = 4.5

#: resnames that are NOT solute (usual solvent and ions), from molechestra.resnames.
#: IONS also carries the usual crystal metals (MG, CA, ZN): for the analysis
#: classification they are ions, although they are NOT bulk solvent for the
#: ntwprt cut (intentional, see resnames.ANALYSIS_IONS).
SOLVENT = BOX_WATER
IONS = ANALYSIS_IONS

#: the 20 canonical ones + AMBER protonation and terminal variants
AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    # protonation state variants (see s02_protonate)
    "HID", "HIE", "HIP", "ASH", "GLH", "LYN", "CYM", "CYX",
    # terminals (ff14SB writes them this way in some flows)
    "NALA", "NARG", "NASN", "NASP", "NCYS", "NGLN", "NGLU", "NGLY", "NHIS",
    "NILE", "NLEU", "NLYS", "NMET", "NPHE", "NPRO", "NSER", "NTHR", "NTRP",
    "NTYR", "NVAL", "CALA", "CARG", "CASN", "CASP", "CCYS", "CGLN", "CGLU",
    "CGLY", "CHIS", "CILE", "CLEU", "CLYS", "CMET", "CPHE", "CPRO", "CSER",
    "CTHR", "CTRP", "CTYR", "CVAL", "ACE", "NME", "NHE",
}

#: how many eigenvalues to ask diagmatrix for. Only --pca-modes are reported,
#: but computing a few more is cheap and lets us say what fraction of the total
#: variance the computed modes cover.
PCA_VECS = 20

#: threshold (A) below which the reactive distance is taken as productive.
#: 4.0 A is the "near attack conformation" criterion that was used in 5G6R:
#: above that the hydride transfer is not possible.
NAC_CUTOFF = value("nac_cutoff")   # F413: the registry

#: The original definition of NAC (Lightstone and Bruice, 1994) asks for TWO
#: things: that the atoms about to react be at van der Waals contact distance
#: AND that the angle resemble that of the transition state. With the distance
#: alone the reactive population is overestimated: a pair can be at 3.5 A with
#: the hydride pointing the other way.
#:
#: molechestra does not pick the angle for you because it depends on the reaction:
#:   * hydride transfer D-H...A -> angle at the H, near 180
#:     (--nac-triplet 'NDP@C4N:NDP@H4N:LIG@C1' --nac-angle 150)
#:   * nucleophilic attack on a carbonyl/iminium -> Burgi-Dunitz trajectory,
#:     ~105 degrees (--nac-angle 90:130)
DEFAULT_NAC_ANGLE = None

#: radius (A) that defines the binding site: protein residues with some atom
#: closer than this to the ligand in the reference. 5 A is the usual "first
#: contact shell" criterion.
SITE_RADIUS = 5.0

#: fewer residues than this are not enough to define a reference frame: the
#: fitting becomes degenerate and the local RMSD would be noise.
SITE_MIN_RES = 4
