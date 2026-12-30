"""resnames.py - the ONE place where the residue names of water, salt ions and
the names a ligand cannot take are defined.

Until 2026-11-24 these sets were written out by hand in ~9 modules and had
drifted apart (F363-F367): the GROMACS export restrained a Li+/Br- salt, the
membrane packing check did not see a Li+ as an ion, the loop QC counted a DOD
water as a heavy clash and the main ligand could be called SOL. Every module
now imports from here; `tests/test_resnames.py` fails if someone writes a
water list by hand again.

Leaf module: it imports nothing from molechestra and nothing heavy, so that any
stage (and the analysis package) can use it without cycles.

The names and where they come from:

  * tleap: `WAT` for every water model (solvateoct/addions of AmberTools 26,
    measured on 3ZDN and 5G6R) and the Joung-Cheatham ions with their `+`/`-`
    (`Na+`, `Cl-`, `K+`, `Li+`, `Rb+`, `Cs+`, `F-`, `Br-`, `I-`).
  * PDB/mmCIF (CCD): `HOH` (water), `DOD` (heavy water, neutron structures),
    `NA`, `CL`, `K`, `IOD` (iodide).
  * other packages: `SOL` (GROMACS), `TIP3` (CHARMM), `T3P`, `H2O`.
"""

from __future__ import annotations

#: the residue name tleap gives to EVERY water it writes (box and crystal: the
#: kept crystal waters are renamed to it by 'separate'/'assemble').
TLEAP_WATER = "WAT"

#: names a water carries in a SOLVATED topology/trajectory (AMBER, GROMACS,
#: CHARMM). This is what `analyze` reads as solvent.
BOX_WATER = frozenset({"WAT", "HOH", "SOL", "TIP3", "T3P"})

#: names a water carries in a CRYSTAL structure (PDB/mmCIF). DOD is heavy water
#: of neutron structures: it is a water like any other.
CRYSTAL_WATER_NAMES = frozenset({"HOH", "WAT", "H2O", "DOD"})

#: every name that is read as water
WATER = BOX_WATER | CRYSTAL_WATER_NAMES

#: monovalent salt ions molechestra (tleap, packmol-memgen) can put in the box,
#: plus their PDB spellings. Any --salt-cation/--salt-anion allowed by the
#: Joung-Cheatham frcmod has to be here, or some step treats it as solute.
SALT_IONS = frozenset({
    "Na+", "Cl-", "K+", "Li+", "Rb+", "Cs+", "Br-", "I-", "F-",
    "NA", "CL", "K", "IOD"})

#: what tleap appends AFTER the solute (solvateoct + addions). The first
#: residue with one of these names is where `ntwprt` cuts the solute
#: (s11_mdinputs). Crystal-only names (DOD, H2O) are not here on purpose: by
#: the time a prmtop exists every water is `WAT`.
BULK_SOLVENT = BOX_WATER | SALT_IONS

#: the ions `analyze` classifies as "not solute" besides the salt: the usual
#: crystal metals. Kept as the analysis package had them (incl. the 'Mg+'/'Ca+'
#: spellings); they are NOT bulk solvent: a crystal Zn stays in the solute.
ANALYSIS_IONS = SALT_IONS | frozenset({"Mg+", "Ca+", "MG", "CA", "ZN"})

#: resnames a ligand (main or --extra-ligand) cannot take: the amino acids with
#: their AMBER variants and caps, the waters of the usual models, the ions and
#: crystal metals, the hemes, and EVERY name read as water/ion above (F324:
#: a ligand called SOL was cut out of the trajectory and of every mask).
_BASE_RESERVED = frozenset("""
ALA ARG ASH ASN ASP CYM CYS CYX GLH GLN GLU GLY HID HIE HIP HIS ILE LEU LYN
LYS MET PHE PRO SER THR TRP TYR VAL ACE NME NHE
WAT HOH TIP3 TIP4 TIP5 SPC SPCE OPC T4E
NA CL K RB CS LI F BR I MG CA ZN MN FE FE2 CU CU1 NI CO CD HG SR BA AG PB
HEM HEME
""".split())

RESERVED = _BASE_RESERVED | frozenset(
    n.upper() for n in (WATER | BULK_SOLVENT | ANALYSIS_IONS))


def is_water(resname: str) -> bool:
    """True if `resname` is read as water (box or crystal name)."""
    return str(resname).strip() in WATER


def is_bulk(resname: str) -> bool:
    """True if `resname` is box solvent or salt (the `ntwprt` cut)."""
    return str(resname).strip() in BULK_SOLVENT
