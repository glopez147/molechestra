"""modres.py - modified amino acids: detect them, decide what to do, carry them.

THE PROBLEM
-----------
A modified residue of the chain (phosphoserine, the Lys-PLP of a transaminase,
the MIO of an ammonia lyase, the carbamylated Lys of a class D beta-lactamase)
comes in the PDB/mmCIF as a HETATM, just like a ligand. Until 2026-09-26
'separate' kept the ATOM records and discarded the rest with a warning, so the
residue DISAPPEARED from the chain:

  * with the default --on-gaps warn, tleap joined the neighbours with a peptide
    bond stretched across the gap;
  * with --on-gaps ter, the chain was cut at the active site;
  * --on-gaps model did not save it: PDBFixer runs BEFORE separating and at that
    point the residue was still there, so it saw nothing to rebuild.

In a transaminase that means losing the catalytic Lys TOGETHER WITH the PLP.

WHAT THIS MODULE DOES
---------------------
1. DETECTS the modified residues that are part of the chain. Three criteria, any
   one of them is enough:
     - the mmCIF says the component is "peptide linking" (_chem_comp.type);
     - the code is in the CATALOGUE below;
     - the geometry: an atom of the residue is at peptide bond distance from the
       C of the previous residue or the N of the next one.
2. DECIDES what to do with each one (the POLICY of its catalogue entry):
     amber        there are published parameters in AmberTools: the leaprc is
                  loaded (phosphorylated ones, MSE, ALY, HYP, GFP chromophores);
     convertir    it is taken back to the parent amino acid without losing
                  information (MSE -> MET: the Se is a crystallography
                  artefact);
     revertir     known crystallisation artefact (CME, the Cys with
                  beta-mercaptoethanol): it is taken back to the parent by
                  default, with a warning;
     parametrizar there are no published parameters: 'param' computes them with
                  the non-standard residue recipe (modres_param.py);
     manual       molechestra cannot parameterise it on its own (SEC: GAFF2 has no
                  selenium). It aborts explaining the ways out.
3. Records everything in modres.json for 'protonate', 'param', 'tleap',
   'analyze' and 'methods'.

DESIGN RULE: a modified residue of the chain is NEVER discarded in silence. If
there is no way to handle it, it aborts with the options (just as with the
metals).

The default protonation states are chosen with literature and with the citation
beside them (VARIANTES). To change them: --modres-variant 'LLP=tipo-II'.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import reskey
from .defaults import value
from .errors import StageError
from .resnames import WATER

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Standard amino acids                                                         #
# --------------------------------------------------------------------------- #
#: heavy atoms of each standard amino acid (without OXT). It is the list a
#: modified residue is REVERTED to its parent with.
PARENT_HEAVY: dict[str, tuple[str, ...]] = {
    "ALA": ("N", "CA", "C", "O", "CB"),
    "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
    "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
    "CYS": ("N", "CA", "C", "O", "CB", "SG"),
    "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
    "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
    "GLY": ("N", "CA", "C", "O"),
    "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
    "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
    "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
    "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
    "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD"),
    "SER": ("N", "CA", "C", "O", "CB", "OG"),
    "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
    "TRP": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3",
            "CZ2", "CZ3", "CH2"),
    "TYR": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ",
            "OH"),
    "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
}
STANDARD = set(PARENT_HEAVY)

#: what is NEVER a residue of the chain even when it is stuck to it
NON_POLYMER = WATER | {
    "NAG", "NDG", "MAN", "BMA", "FUC", "GAL", "GLC", "SO4", "PO4", "GOL",
    "EDO", "PEG", "ACT", "CL", "NA", "K"}

#: terminal caps that ff14SB already provides (aminont12.lib / aminoct12.lib):
#: CCD code -> AMBER unit. The heavy atoms have the same names in both
#: (ACE: C, O, CH3; NME: N, C; NH2/NHE: N), checked on 2026-11-12 against the
#: CCD and the .lib of AmberTools 26. They are not modified residues (F117).
AMBER_CAPS = {"ACE": "ACE", "NME": "NME", "NH2": "NHE"}

#: distance (A) below which C(i)...N(i+1) is a peptide bond
PEPTIDE_BOND = 1.75

#: citations (verified in PubMed on 2026-09-26). They are referenced by key from
#: the catalogue and from methods.py.
CITATIONS: dict[str, str] = {
    "homeyer2006": "Homeyer N, Horn AHC, Lanig H, Sticht H. AMBER force-field "
                   "parameters for phosphorylated amino acids in different "
                   "protonation states: phosphoserine, phosphothreonine, "
                   "phosphotyrosine, and phosphohistidine. J Mol Model "
                   "2006;12:281-289. doi:10.1007/s00894-005-0028-4",
    "steinbrecher2012": "Steinbrecher T, Latzer J, Case DA. Revised AMBER "
                        "parameters for bioorganic phosphates. J Chem Theory "
                        "Comput 2012;8:4405-4412. doi:10.1021/ct300613v",
    "breyfogle2023": "Breyfogle KL, Blood DL, Rosnik AM, Krueger BP. Molecular "
                     "dynamics force field parameters for the EGFP chromophore "
                     "and some of its analogues. J Phys Chem B "
                     "2023;127:5772-5788. doi:10.1021/acs.jpcb.3c01486",
    "dajnowicz2017": "Dajnowicz S, Johnston RC, Parks JM, et al. Direct "
                     "visualization of critical hydrogen atoms in a pyridoxal "
                     "5'-phosphate enzyme. Nat Commun 2017;8:955. "
                     "doi:10.1038/s41467-017-01060-y",
    "schwede1999": "Schwede TF, Retey J, Schulz GE. Crystal structure of "
                   "histidine ammonia-lyase revealing a novel polypeptide "
                   "modification as the catalytic electrophile. Biochemistry "
                   "1999;38:5355-5361. doi:10.1021/bi982929q",
    "golemi2001": "Golemi D, Maveyraud L, Vakulenko S, Samama JP, Mobashery S. "
                  "Critical involvement of a carbamylated lysine in catalytic "
                  "function of class D beta-lactamases. Proc Natl Acad Sci USA "
                  "2001;98:14280-14285. doi:10.1073/pnas.241442898",
    "murakami2000": "Murakami T, Nojiri M, Nakayama H, et al. Post-"
                    "translational modification is essential for catalytic "
                    "activity of nitrile hydratase. Protein Sci "
                    "2000;9:1024-1030. doi:10.1110/ps.9.5.1024",
    "dierks2003": "Dierks T, Schmidt B, Borissenko LV, et al. Multiple "
                  "sulfatase deficiency is caused by mutations in the gene "
                  "encoding the human C(alpha)-formylglycine generating "
                  "enzyme. Cell 2003;113:435-444. "
                  "doi:10.1016/s0092-8674(03)00347-7",
    "janes1990": "Janes SM, Mu D, Wemmer D, et al. A new redox cofactor in "
                 "eukaryotic enzymes: 6-hydroxydopa at the active site of "
                 "bovine serum amine oxidase. Science 1990;248:981-987. "
                 "doi:10.1126/science.2111581",
}


# --------------------------------------------------------------------------- #
# Catalogue                                                                    #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Variant:
    """A named protonation state.

    `changes` = ((atom, nH, formal_charge), ...) on top of what the valence
    rules of ccd.protonation_from_bonds deduce. `charge` is the EXPECTED net
    charge of the residue: it is compared with the one the construction gives
    and if they differ it aborts (it is the way of finding out that the CCD
    carries another chemistry)."""
    name: str
    changes: tuple = ()
    charge: int | None = None
    description: str = ""
    citation: str | None = None


@dataclass(frozen=True)
class ModRes:
    code: str                     #: CCD code
    name: str
    parent: str                      #: amino acid it derives from
    families: tuple[str, ...] = ()  #: enzymes where it is catalytic or typical
    policy: str = "parametrizar"  #: amber|convertir|revertir|parametrizar|manual
    library: str | None = None     #: phosaa | modaa | xfp | nativo (amber policy)
    unit: str | None = None       #: AMBER unit name (amber policy)
    charge: int | None = None        #: net charge (amber policy)
    rename: tuple = ()           #: ((pdb_name, lib_name), ...)
    variants: tuple[Variant, ...] = ()
    head: str | None = "N"        #: atom that joins the previous residue
    tail: str | None = "C"          #: atom that joins the next one
    standard_backbone: bool = True #: normal N-CA-C-O (ff14SB types)
    reactive_atoms: tuple = ()           #: ((atom, role), ...) for 'reactions'
    note: str = ""
    citation: str | None = None

    def variant(self, wanted: str | None = None) -> Variant | None:
        if not self.variants:
            return None
        if wanted is None:
            return self.variants[0]
        for v in self.variants:
            if v.name == wanted:
                return v
        return None


_PHOSPHO = ("kinases and enzymes regulated by phosphorylation",)

CATALOGUE: tuple[ModRes, ...] = (
    # ---------------- level A: parameters AmberTools already has ----------- #
    ModRes("MSE", "selenomethionine", "MET", ("any (SAD/MAD phasing)",),
           policy="convertir", library="modaa", unit="MSE", charge=0,
           note="The Se is a phasing artefact. By default it is converted to "
                "MET (SE->SD). With --mse keep it is kept with the parameters "
                "of leaprc.protein.ff14SB_modAA."),
    ModRes("SEP", "phosphoserine", "SER", _PHOSPHO, policy="amber",
           library="phosaa", unit="SEP", charge=-2,
           note="Dianionic by default (pKa2 of the phosphate ~5.6-5.8). The "
                "monoanionic one is S1P: --res-state A:338=S1P.",
           citation="homeyer2006"),
    ModRes("TPO", "phosphothreonine", "THR", _PHOSPHO, policy="amber",
           library="phosaa", unit="TPO", charge=-2,
           note="Monoanionic: --res-state CHAIN:RESID=T1P.",
           citation="homeyer2006"),
    ModRes("PTR", "phosphotyrosine", "TYR", _PHOSPHO, policy="amber",
           library="phosaa", unit="PTR", charge=-2,
           note="Monoanionic: Y1P (in the AMBER lib the phenolic O of Y1P is "
                "called OG; molechestra renames it on its own).",
           citation="homeyer2006"),
    ModRes("NEP", "N-phosphohistidine", "HIS",
           ("histidine kinases", "nucleoside diphosphate kinase",
            "phosphoglycerate mutase"), policy="amber", library="phosaa",
           unit=None, charge=-1,
           note="The AMBER unit is chosen by the phosphorylated N: ND1 -> H2D, "
                "NE2 -> H2E (charge -1). The neutral ones (H1D/H1E) with "
                "--res-state.",
           citation="homeyer2006"),
    ModRes("HIP", "ND1-phosphohistidine (the CCD code, NOT the AMBER His+)",
           "HIS", ("histidine kinases",), policy="amber", library="phosaa",
           unit=None, charge=-1,
           note="CAREFUL: in the CCD 'HIP' is phosphohistidine; in AMBER HIP "
                "is the doubly protonated His. It is only treated as "
                "phosphohistidine if it comes as a HETATM and has phosphorus.",
           citation="homeyer2006"),
    ModRes("ALY", "N6-acetyl-lysine", "LYS", ("deacetylases (sirtuins, HDAC)",),
           policy="amber", library="modaa", unit="ALY", charge=0),
    ModRes("HYP", "4-hydroxyproline", "PRO",
           ("collagen", "prolyl hydroxylases (product)"), policy="amber",
           library="nativo", unit="HYP", charge=0,
           note="It is in ff14SB/ff19SB: nothing has to be loaded."),
    ModRes("CRO", "GFP chromophore (Thr-Tyr-Gly)", "GLY",
           ("fluorescent proteins",), policy="amber", library="xfp",
           unit="CRO", charge=-1, head="N1", tail="C3",
           standard_backbone=False,
           note="Phenolate (-1), the fluorescent form of EGFP.",
           citation="breyfogle2023"),
    ModRes("CR2", "GFP chromophore (Gly-Tyr-Gly)", "GLY",
           ("fluorescent proteins",), policy="amber", library="xfp",
           unit="CR2", charge=-1, head="N1", tail="C3",
           standard_backbone=False, citation="breyfogle2023"),
    ModRes("CRF", "ECFP chromophore (Thr-Trp-Gly)", "GLY",
           ("fluorescent proteins",), policy="amber", library="xfp",
           unit="CRF", charge=0, head="N1", tail="C3",
           standard_backbone=False, citation="breyfogle2023"),
    ModRes("NRQ", "mCherry chromophore", "GLY", ("fluorescent proteins",),
           policy="amber", library="xfp", unit="NRQ", charge=-1,
           head="N1", tail="C3", standard_backbone=False,
           citation="breyfogle2023"),
    ModRes("CRQ", "DsRed chromophore", "GLY", ("fluorescent proteins",),
           policy="amber", library="xfp", unit="CRQ", charge=-1,
           head="N", tail="C3", standard_backbone=False,
           citation="breyfogle2023"),

    # ---------------- crystallisation artefacts ---------------------------- #
    ModRes("CME", "S,S-(2-hydroxyethyl)thiocysteine", "CYS",
           policy="revertir",
           note="Beta-mercaptoethanol adduct from the buffer: it is reverted "
                "to CYS. If it is real in your system, --modres-keep CME."),
    ModRes("CSX", "S-oxycysteine", "CYS", policy="revertir",
           note="It is usually radiation damage or oxidation of the crystal: "
                "it is reverted to CYS. If it is real, --modres-keep CSX."),

    # ---------------- level B: they get parameterised ---------------------- #
    ModRes("LLP", "Lys-PLP (internal aldimine)", "LYS",
           ("transaminases (ATA, AAT, BCAT)", "decarboxylases",
            "racemases", "PLP-dependent lyases and synthases"),
           variants=(
               Variant("tipo-I", (("N1", 1, 1), ("NZ", 0, 0), ("O3", 0, -1)),
                        charge=-2,
                        description="N1 protonated, NEUTRAL Schiff base, O3' "
                                    "phenolate, phosphate 2-. What is SEEN by "
                                    "neutrons in aspartate aminotransferase "
                                    "at pH 7.5 (type I fold: Asp on N1).",
                        citation="dajnowicz2017"),
               Variant("tipo-II", (("N1", 0, 0), ("NZ", 1, 1), ("O3", 0, -1)),
                        charge=-2,
                        description="N1 NEUTRAL, Schiff base protonated, O3' "
                                    "phenolate. Tryptophan synthase (type II "
                                    "fold, Ser on N1), after the discussion "
                                    "in Dajnowicz 2017.",
                        citation="dajnowicz2017"),
               Variant("cetoenamina", (("N1", 1, 1), ("NZ", 1, 1),
                                        ("O3", 0, -1)), charge=-1,
                        description="N1 and Schiff base protonated, O3' "
                                    "phenolate: the low pH form (Dajnowicz "
                                    "2017, structure at pH 4) and that of many "
                                    "classic models."),
               Variant("reglas", (), charge=-2,
                        description="what the valence rules give: N1 and "
                                    "Schiff base neutral, O3' hydroxyl."),
           ),
           reactive_atoms=(("C4'", "electrophile (transimination)"),
                      ("NZ", "Schiff base / general base"),
                      ("N1", "electron sink")),
           note="The protonation state of the PLP DEPENDS ON THE FOLD. Default "
                "type I (transaminases). For a type II enzyme (tryptophan "
                "synthase, serine dehydratase) use --modres-variant "
                "LLP=tipo-II.",
           citation="dajnowicz2017"),
    ModRes("KCX", "carbamylated Lys", "LYS",
           ("class D beta-lactamases (OXA)", "urease", "phosphotriesterase",
            "RuBisCO", "dihydroorotase"),
           variants=(Variant("carbamato", (), charge=-1,
                               description="deprotonated carbamate (-1)."),),
           reactive_atoms=(("OQ1", "general base"), ("OQ2", "general base")),
           note="In urease/PTE it coordinates metals: without a bonded model "
                "of the metal the site is not well described (see "
                "--keep-ions).",
           citation="golemi2001"),
    ModRes("MDO", "MIO (4-methylidene-imidazol-5-one, Ala-Ser-Gly)", "GLY",
           ("phenylalanine ammonia lyase (PAL)", "tyrosine ammonia lyase "
            "(TAL)", "histidine ammonia lyase (HAL)", "MIO aminomutases"),
           head="N1", tail="C3", standard_backbone=False,
           variants=(Variant("neutra", (), charge=0,
                               description="neutral MIO."),),
           reactive_atoms=(("CB2", "electrophile (methylidene)"),),
           note="Three residues cyclised into one: the numbering jumps 2 "
                "positions after the MIO and that is NOT a gap.",
           citation="schwede1999"),
    ModRes("CSO", "sulfenic Cys (Cys-SOH)", "CYS",
           ("nitrile hydratase (alphaCys114)", "peroxiredoxins",
            "NADH peroxidase"),
           variants=(
               Variant("sulfenico", (("OD", 1, 0),), charge=0,
                        description="neutral sulfenic acid (Cys-SOH)."),
               Variant("sulfenato", (("OD", 0, -1),), charge=-1,
                        description="sulfenate (Cys-SO-)."),
           ),
           reactive_atoms=(("SG", "nucleophile/electrophile"), ("OD", "ligand")),
           note="In nitrile hydratase it is coordinated to the Fe/Co of the "
                "active site: without a bonded model of the metal, the site is "
                "not right.",
           citation="murakami2000"),
    ModRes("CSD", "sulfinic Cys (Cys-SO2-)", "CYS",
           ("nitrile hydratase (alphaCys112)", "thiocyanate hydrolase"),
           variants=(Variant("sulfinato", (), charge=-1,
                               description="sulfinate (-1)."),),
           reactive_atoms=(("OD1", "general base"),),
           citation="murakami2000"),
    ModRes("OCS", "sulfonic Cys (Cys-SO3-)", "CYS", (),
           variants=(Variant("sulfonato", (), charge=-1),),
           note="Frequent as oxidation damage: if it is not real in your "
                "system, --modres-revert OCS."),
    ModRes("CSS", "S-sulfanylcysteine (persulfide)", "CYS",
           ("sulfurtransferases (rhodanese)", "cysteine desulfurases"),
           variants=(
               Variant("persulfuro-anion", (), charge=-1,
                        description="deprotonated persulfide (Cys-S-S-)."),
               Variant("persulfuro-neutro", (("SD", 1, 0),), charge=0),
           ),
           reactive_atoms=(("SD", "nucleophile (sulfane sulfur)"),)),
    ModRes("TPQ", "topaquinone (TPQ)", "TYR",
           ("copper amine oxidases (CAO)",),
           variants=(
               Variant("anion", (("O4", 0, -1),), charge=-1,
                        description="O4 deprotonated: the resting TPQ is a "
                                    "monoanion at neutral pH."),
               Variant("neutra", (), charge=0),
           ),
           reactive_atoms=(("C5", "electrophile (attack of the amine)"),),
           note="It coordinates Cu in the 'off-copper'/'on-copper' form: "
                "without a bonded model of the metal, check the geometry.",
           citation="janes1990"),
    ModRes("FGL", "formylglycine (FGly)", "GLY", ("sulfatases",),
           variants=(Variant("reglas", ()),),
           reactive_atoms=(("CB", "electrophile (aldehyde/gem-diol)"),),
           note="In the active site it is usually hydrated (gem-diol, code "
                "DDZ). In many PDB entries it comes INCOMPLETE: molechestra detects "
                "it.",
           citation="dierks2003"),
    ModRes("DDZ", "3,3-dihydroxyalanine (hydrated FGly)", "ALA",
           ("sulfatases",), variants=(Variant("gem-diol", (), charge=0),),
           reactive_atoms=(("CB", "electrophile"),), citation="dierks2003"),
    ModRes("MLY", "N6,N6-dimethyl-lysine", "LYS",
           ("methyltransferases (product)",),
           variants=(Variant("protonada", (("NZ", 1, 1),), charge=1,
                               description="protonated tertiary amine (+1)."),
                      Variant("neutra", (), charge=0)),
           note="Very often it is an ARTEFACT of the reductive methylation "
                "used for crystallisation: if that is the case, "
                "--modres-revert MLY."),
    ModRes("M3L", "N6,N6,N6-trimethyl-lysine", "LYS",
           ("methyltransferases (product)",),
           variants=(Variant("amonio", (), charge=1),)),
    ModRes("CGU", "gamma-carboxyglutamate", "GLU",
           ("coagulation factors (Gla domain)",),
           variants=(Variant("dianion", (), charge=-2),)),
    ModRes("TYS", "O-sulfotyrosine", "TYR", (),
           variants=(Variant("sulfato", (), charge=-1),)),
    ModRes("SNC", "S-nitrosocysteine", "CYS", (),
           variants=(Variant("neutra", (), charge=0),)),
    ModRes("PCA", "pyroglutamate (N-terminal)", "GLU", (), head=None,
           variants=(Variant("neutra", (), charge=0),),
           note="Cyclised N-terminal residue: it has no head."),

    # ---------------- not supported on their own --------------------------- #
    ModRes("SEC", "selenocysteine", "CYS",
           ("glutathione peroxidase", "thioredoxin reductase",
            "formate dehydrogenase H"), policy="manual",
           note="GAFF2 has no selenium types: a published parameter set is "
                "needed. Ways out: --modres-revert SEC (it stays as CYS, the "
                "chemistry changes) or parameterise it by hand."),
)

BY_CODE: dict[str, ModRes] = {e.code: e for e in CATALOGUE}

#: alternative states of the residues with an AMBER library, for --res-state
AMBER_STATES: dict[str, tuple[str, ...]] = {
    "SEP": ("SEP", "S1P"), "S1P": ("SEP", "S1P"),
    "TPO": ("TPO", "T1P"), "T1P": ("TPO", "T1P"),
    "PTR": ("PTR", "Y1P"), "Y1P": ("PTR", "Y1P"),
    "H2D": ("H1D", "H2D"), "H1D": ("H1D", "H2D"),
    "H2E": ("H1E", "H2E"), "H1E": ("H1E", "H2E"),
}

#: net charge of each AMBER unit (checked by adding up the charges of the .lib
#: of AmberTools 26 on the GPU station, 2026-09-26)
UNIT_CHARGE: dict[str, int] = {
    "SEP": -2, "S1P": -1, "TPO": -2, "T1P": -1, "PTR": -2, "Y1P": -1,
    "H1D": 0, "H2D": -1, "H1E": 0, "H2E": -1, "ALY": 0, "MSE": 0, "HYP": 0,
    "CRO": -1, "CR2": -1, "CRF": 0, "NRQ": -1, "CRQ": -1,
}

#: atom renamings the AMBER .lib requires with respect to the PDB
UNIT_RENAMES: dict[str, dict[str, str]] = {
    "Y1P": {"OH": "OG"},
}

#: ALL the residue names that can be left in the protein because of this module.
#: 'analyze' counts them as protein (otherwise an LLP splits the chain in two).
PROTEIN_RESNAMES: frozenset = frozenset(
    set(BY_CODE) | set(UNIT_CHARGE) | set(AMBER_STATES))


def lookup(ccd_code: str) -> ModRes | None:
    return BY_CODE.get((ccd_code or "").strip().upper())


def leaprc_of(lib_name: str | None, protein_ff: str) -> str | None:
    """The leaprc that has to be loaded for a library, according to the protein
    force field. None if it is not needed (native) or does not apply."""
    ff = (protein_ff or value("protein_ff")).lower()
    if lib_name == "phosaa":
        if ff == "ff19sb":
            return "leaprc.phosaa19SB"
        if ff != "ff14sb":
            LOG.warning("modres: there are no phosphorylated-residue "
                        "parameters specific to %s; those of ff14SB are used "
                        "(leaprc.phosaa14SB).", protein_ff)
        return "leaprc.phosaa14SB"
    if lib_name == "modaa":
        return ("leaprc.protein.ff19SB_modAA" if ff == "ff19sb"
                else "leaprc.protein.ff14SB_modAA")
    if lib_name == "xfp":
        return "leaprc.xFPchromophores"
    return None


# --------------------------------------------------------------------------- #
# Detection                                                                    #
# --------------------------------------------------------------------------- #
@dataclass
class Finding:
    chain: str
    resseq: int
    icode: str
    code: str
    atoms: list = field(default_factory=list)   # pdbio.Atom
    cif_type: str | None = None
    cif_parent: str | None = None
    reason: str = ""

    @property
    def key(self) -> tuple:
        return reskey.make(self.chain, self.resseq, self.icode)

    @property
    def label(self) -> str:
        return f"{self.code} {self.chain}:{self.resseq}{self.icode}"


def cif_info(cif: Path | None) -> dict:
    """What the mmCIF says about each component: {code: {"tipo", "padre"}}.

    `_chem_comp.type` ("L-peptide linking", "non-polymer", ...) and
    `_pdbx_struct_mod_residue.parent_comp_id`. Empty if the input is a .pdb or
    if gemmi is not there."""
    if not cif or Path(cif).suffix.lower() not in (".cif", ".mmcif"):
        return {}
    try:
        import gemmi
    except ImportError:
        return {}
    try:
        block = gemmi.cif.read(str(cif)).sole_block()
    except Exception as e:                          # pragma: no cover  # noqa: BLE001
        LOG.debug("modres: I could not read %s (%s)", cif, e)
        return {}
    out: dict[str, dict] = {}
    for row in block.find("_chem_comp.", ["id", "type"]):
        out[gemmi.cif.as_string(row[0]).upper()] = {
            "tipo": gemmi.cif.as_string(row[1]), "padre": None}
    for row in block.find("_pdbx_struct_mod_residue.",
                          ["label_comp_id", "parent_comp_id"]):
        comp = gemmi.cif.as_string(row[0]).upper()
        out.setdefault(comp, {"tipo": None, "padre": None})
        out[comp]["padre"] = gemmi.cif.as_string(row[1]).upper()
    return out


def covalent_bonds(cif: Path | None) -> list[dict]:
    """Covalent bonds declared in `_struct_conn` (conn_type 'covale').

    It is the only reliable source for a COVALENT cofactor (FAD bound to His or
    Cys, PLP bound to Lys when it does not come as LLP): geometry alone does not
    tell a bond from a short contact."""
    if not cif or Path(cif).suffix.lower() not in (".cif", ".mmcif"):
        return []
    try:
        import gemmi
        block = gemmi.cif.read(str(cif)).sole_block()
    except Exception:                               # pragma: no cover  # noqa: BLE001
        return []
    cif_fields = ["conn_type_id", "ptnr1_auth_asym_id", "ptnr1_auth_comp_id",
              "ptnr1_auth_seq_id", "ptnr1_label_atom_id",
              "ptnr2_auth_asym_id", "ptnr2_auth_comp_id",
              "ptnr2_auth_seq_id", "ptnr2_label_atom_id"]
    out = []
    for row in block.find("_struct_conn.", cif_fields):
        v = [gemmi.cif.as_string(row[i]) for i in range(len(cif_fields))]
        if v[0].lower() != "covale":
            continue
        try:
            out.append({"chain1": v[1], "res1": v[2].upper(),
                        "num1": int(v[3]), "atom1": v[4],
                        "chain2": v[5], "res2": v[6].upper(),
                        "num2": int(v[7]), "atom2": v[8]})
        except ValueError:
            continue
    return out


def _dist(a, b) -> float:
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


def detect(atoms: list, cif: Path | None = None,
             exclude: set | None = None) -> list[Finding]:
    """Modified residues that are part of the protein chain.

    `atoms` are those of full.pdb (pdbio.Atom). `exclude` = resnames known NOT
    to belong to the chain (the cofactor, the reference ligand)."""
    exclude = {x.upper() for x in (exclude or set())} | NON_POLYMER
    info = cif_info(cif)

    # residues in file order, per chain
    residues: dict[tuple, list] = {}
    order: list[tuple] = []
    for at in atoms:
        res_key = reskey.of(at)
        if res_key not in residues:
            residues[res_key] = []
            order.append(res_key)
        residues[res_key].append(at)

    findings: list[Finding] = []
    for i, res_key in enumerate(order):
        ats = residues[res_key]
        if ats[0].record != "HETATM":
            continue
        comp = ats[0].resname.strip().upper()
        if (comp in AMBER_CAPS and comp not in exclude
                and _joined_to_chain(i, order, residues)):
            # only if it is joined to the chain: a loose NME is methylamine
            # (a ligand)
            findings.append(Finding(*res_key, comp, ats, reason="tapa"))
            continue
        if comp in exclude or comp in STANDARD:
            if comp in STANDARD:
                # a standard one written as HETATM (happens in some old PDBs)
                findings.append(Finding(*res_key, comp, ats, reason="estandar"))
            continue
        comp_info = info.get(comp, {})
        comp_type = comp_info.get("tipo") or ""
        reasons = []
        if "peptide linking" in comp_type.lower():
            reasons.append("mmCIF: peptide linking")
        if comp in BY_CODE:
            reasons.append("catalogue")
        if _joined_to_chain(i, order, residues):
            reasons.append("peptide bond with a neighbour")
        if not reasons:
            continue
        # 'HIP' in the CCD is phosphohistidine; without phosphorus it is
        # something else: the AMBER His+ written as HETATM, or a phospho-His
        # with the phosphate not modelled. F41 (2026-09-30): it used to be
        # skipped and the residue fell among the discarded HETATM -> a gap in
        # the chain. If it is in the chain, it goes in as HIS and the
        # protonation state is decided by 'protonate'.
        if comp == "HIP" and not any((a.element or "").upper() == "P"
                                    for a in ats):
            if (_joined_to_chain(i, order, residues)
                    or "peptide linking" in comp_type.lower()):
                LOG.warning("modres: %s%d%s is HIP with no phosphorus: it is "
                            "treated as HIS (the state is decided by "
                            "'protonate'). If it was a phosphohistidine with "
                            "the phosphate not modelled, the modification is "
                            "lost.", res_key[0], res_key[1], res_key[2] or "")
                for a in ats:
                    a.resname = "HIS"
                findings.append(Finding(*res_key, "HIS", ats,
                                          reason="estandar"))
            continue
        findings.append(Finding(*res_key, comp, ats, cif_type=comp_type or None,
                                  cif_parent=comp_info.get("padre"),
                                  reason=", ".join(reasons)))
    return findings


def _joined_to_chain(i: int, order: list, residues: dict) -> bool:
    """Is any atom of residue i at peptide bond distance from the C of the
    previous residue or the N of the next one (same chain)?"""
    ats = residues[order[i]]
    chain = order[i][0]
    neighbours = []
    if i > 0 and order[i - 1][0] == chain:
        neighbours += [a for a in residues[order[i - 1]] if a.name == "C"]
    if i + 1 < len(order) and order[i + 1][0] == chain:
        neighbours += [a for a in residues[order[i + 1]] if a.name == "N"]
    return any(_dist(a, v) <= PEPTIDE_BOND
               for a in ats if (a.element or "").upper() != "H" for v in neighbours)


# --------------------------------------------------------------------------- #
# Plan: what to do with each finding                                           #
# --------------------------------------------------------------------------- #
def parse_list(spec: str | None) -> tuple[set[str], set[tuple]]:
    """'all' | 'CME,CSO' | 'A:112,B:12' (mixable) -> (codes, residues).
    'all' is returned as the code '*'."""
    codes: set[str] = set()
    residues: set[tuple] = set()
    if not spec:
        return codes, residues
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.lower() == "all":
            codes.add("*")
        elif ":" in tok:
            ch, num = tok.split(":", 1)
            icode = ""
            if num and num[-1].isalpha():
                num, icode = num[:-1], num[-1]
            try:
                residues.add(reskey.make(ch, num, icode))
            except ValueError:
                raise StageError(f"[separate] malformed residue: '{tok}'. "
                                 "Format: CHAIN:NUMBER (e.g. A:180).")
        else:
            codes.add(tok.upper())
    return codes, residues


def parse_variants(spec: str | None) -> dict[str, str]:
    """'LLP=tipo-II,CSO=sulfenato' -> {'LLP': 'tipo-II', 'CSO': 'sulfenato'}."""
    out: dict[str, str] = {}
    if not spec:
        return out
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise StageError(f"[separate] --modres-variant is malformed: "
                             f"'{tok}'. Format: CODE=VARIANT, e.g. "
                             "'LLP=tipo-II'.")
        comp, var = tok.split("=", 1)
        comp = comp.strip().upper()
        e = lookup(comp)
        if e is not None and e.variants and e.variant(var.strip()) is None:
            raise StageError(
                f"[separate] {comp} does not have the variant '{var.strip()}'. "
                f"Variants: {', '.join(v.name for v in e.variants)}.")
        out[comp] = var.strip()
    return out


def parse_variants_free(spec: str | None) -> dict[str, str]:
    """'LLP=a.frcmod,KCX=b.frcmod' -> {'LLP': 'a.frcmod', ...}, without
    validating against the catalogue (for --modres-frcmod)."""
    out: dict[str, str] = {}
    for tok in str(spec or "").split(","):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip().upper()] = v.strip()
    return out


def _selected(codes: set, residues: set, h: Finding) -> bool:
    return "*" in codes or h.code in codes or h.key in residues


def plan(findings: list[Finding], args, cif: Path | None = None
               ) -> list[dict]:
    """Decides the policy of each modified residue. Aborts if any of them cannot
    be handled, with the possible ways out in the message."""
    from . import ccd

    rev_c, rev_r = parse_list(getattr(args, "modres_revert", None))
    keep_c, keep_r = parse_list(getattr(args, "modres_keep", None))
    variants_by_code = parse_variants(getattr(args, "modres_variant", None))
    mse = (getattr(args, "mse", None) or "met").lower()
    if mse not in ("met", "keep"):
        raise StageError(f"[separate] --mse '{mse}' does not exist: use 'met' "
                         "(default, converts to MET) or 'keep'.")

    plans, problems = [], []
    bonds_cache: dict[str, list] = {}
    for h in findings:
        e = lookup(h.code)
        parent_aa = (e.parent if e else None) or h.cif_parent
        plan = {"chain": h.chain, "resseq": h.resseq, "icode": h.icode,
                "codigo": h.code, "parent": parent_aa, "motivo": h.reason,
                "policy": None, "unit": None, "library": None,
                "variante": None, "carga": None, "cabeza": "N", "cola": "C",
                "esqueleto_estandar": True, "faltan": []}
        if h.reason in ("estandar", "tapa"):
            plan.update(policy="estandar",
                        unit=AMBER_CAPS.get(h.code, h.code), carga=None)
            plans.append(plan)
            continue

        revert_asked = _selected(rev_c, rev_r, h)
        keep_asked = _selected(keep_c, keep_r, h)
        policy = e.policy if e else "parametrizar"
        if e and e.code == "MSE":
            policy = "amber" if mse == "keep" else "convertir"
        if policy == "revertir" and keep_asked:
            policy = "parametrizar"
        if revert_asked:
            policy = "revertir"

        if policy == "revertir" and parent_aa not in PARENT_HEAVY:
            problems.append(f"{h.label}: reverting was asked for but its "
                             f"parent amino acid is not known.")
            continue

        plan["policy"] = policy
        if e:
            plan.update(cabeza=e.head, cola=e.tail,
                        esqueleto_estandar=e.standard_backbone)

        if policy == "amber":
            plan["library"] = e.library
            plan["unit"] = e.unit or _phosphohis_unit(h)
            plan["carga"] = UNIT_CHARGE.get(plan["unit"], e.charge)
        elif policy == "convertir":
            plan.update(unit="MET", carga=0)
        elif policy == "revertir":
            plan.update(unit=parent_aa, carga=None)
        elif policy == "manual":
            problems.append(f"{h.label} ({e.name}): {e.note}")
            continue
        elif policy == "parametrizar":
            if h.code not in bonds_cache:
                bonds_cache[h.code] = ccd.component_bonds(cif, h.code) \
                    if cif else []
            bonds = bonds_cache[h.code]
            if not bonds:
                problems.append(
                    f"{h.label}: it has to be parameterised and the input "
                    f"does not carry its chemistry (_chem_comp_bond). Pass the "
                    f"RCSB mmCIF instead of the .pdb, or --modres-revert "
                    f"{h.code}.")
                continue
            missing = missing_atoms(h, bonds)
            if missing:
                problems.append(
                    f"{h.label}: the residue is INCOMPLETE in the "
                    f"structure; {', '.join(missing)} are missing. A half "
                    f"molecule cannot be parameterised. Ways out: complete it "
                    f"by hand or --modres-revert {h.chain}:{h.resseq}.")
                continue
            var = e.variant(variants_by_code.get(h.code)) if e else None
            if e and e.variants and var is None:
                problems.append(f"{h.label}: unknown variant "
                                 f"'{variants_by_code.get(h.code)}'.")
                continue
            plan["unidad"] = h.code
            plan["variante"] = var.name if var else "reglas"
            plan["carga"] = var.charge if var else None
            if not e:
                LOG.warning(
                    "modres: %s is not in the molechestra catalogue: it is going to "
                    "be parameterised with the protonation the VALENCE RULES "
                    "give (not curated with literature). Check its protonation "
                    "state before trusting the system.", h.label)
        plans.append(plan)

    if problems:
        raise StageError(
            "[separate] there are modified residues in the chain that molechestra "
            "cannot handle on its own:\n  * " + "\n  * ".join(problems) +
            "\n  Discarding them would leave a gap in the chain (or cut it at "
            "the active site), which is\n  exactly what must not be done in "
            "silence. See 'molechestra params --modres'.")

    _check_variants_consistent(plans)
    return plans


def _check_variants_consistent(plans: list[dict]) -> None:
    """Two copies of the same code with different variants would need two
    different units in tleap: it is not supported (and it is almost never what
    is wanted)."""
    seen: dict[str, str] = {}
    for p in plans:
        if p["policy"] != "parametrizar":
            continue
        previous = seen.setdefault(p["codigo"], p["variante"])
        if previous != p["variante"]:
            raise StageError(f"[separate] {p['codigo']} appears with two "
                             "different variants; in one and the same system "
                             "all the copies use the same one.")


def missing_atoms(h: Finding, bonds: list[dict]) -> list[str]:
    """Heavy atoms the dictionary describes and the structure does not have."""
    heavy = {n for b in bonds for n in (b["a1"], b["a2"])
               if not n.upper().startswith("H") and n.upper() != "OXT"}
    present = {a.name for a in h.atoms}
    return sorted(heavy - present)


def _phosphohis_unit(h: Finding) -> str:
    """H2D if the phosphorus hangs off ND1, H2E if it hangs off NE2 (by
    distance)."""
    p = [a for a in h.atoms if (a.element or "").upper() == "P"
         or a.name == "P"]
    nd1 = [a for a in h.atoms if a.name == "ND1"]
    ne2 = [a for a in h.atoms if a.name == "NE2"]
    if p and nd1 and ne2:
        return "H2D" if _dist(p[0], nd1[0]) < _dist(p[0], ne2[0]) else "H2E"
    LOG.warning("modres: %s: I could not decide which N is phosphorylated; "
                "NE2 (H2E) is assumed.", h.label)
    return "H2E"


# --------------------------------------------------------------------------- #
# Applying the plan in 'separate'                                              #
# --------------------------------------------------------------------------- #
def apply(finding: Finding, plan: dict) -> list:
    """Returns the atoms of the residue already transformed, as ATOM."""
    out = []
    pol = plan["policy"]
    parent_aa = plan.get("parent")
    for a in finding.atoms:
        if (a.element or "").upper() == "H":
            continue                     # tleap rebuilds them from the .lib
        if a.name == "OXT" and pol != "estandar":
            continue                     # a chain residue does not carry it
        a.record = "ATOM"
        if pol == "convertir":                     # MSE -> MET
            a.resname = "MET"
            if a.name == "SE":
                a.name, a.element = "SD", "S"
        elif pol == "revertir":
            if a.name not in PARENT_HEAVY[parent_aa]:
                continue
            a.resname = parent_aa
        elif pol == "amber" and plan.get("unit"):
            # already with the AMBER unit name: the CCD 'HIP' (phospho-His)
            # must not reach pdb2pqr, which would take it for the protonated
            # His
            unit = plan["unit"]
            a.resname = unit
            a.name = UNIT_RENAMES.get(unit, {}).get(a.name, a.name)
        out.append(a)
    return out


def change_state(atoms: list, new: str) -> None:
    """--res-state on a residue with an AMBER library (SEP -> S1P, ...):
    changes the resname and applies the renamings the new unit requires."""
    old = atoms[0].resname if atoms else None
    forward = UNIT_RENAMES.get(new, {})
    back = {v: k for k, v in UNIT_RENAMES.get(old, {}).items()}
    for a in atoms:
        a.resname = new
        a.name = forward.get(back.get(a.name, a.name), back.get(a.name, a.name))


def summary(plans: list[dict]) -> str:
    if not plans:
        return ""
    return ", ".join(f"{p['codigo']} {p['chain']}:{p['resseq']}"
                     f"{p['icode']}->{p['policy']}"
                     + (f"({p['variante']})" if p.get("variante") else "")
                     for p in plans)


def save(path: Path, plans: list[dict]) -> None:
    path.write_text(json.dumps(plans, indent=2), encoding="utf-8")


def load(path: Path) -> list[dict]:
    """The plans 'separate' wrote, with their keys in English.

    F854: a `modres.json` from a run before 2026-12-22 has them in Spanish and
    is re-read by 'protonate', 'param' and 'tleap' long after 'separate'
    wrote it, so it goes through the same table as `state.json`. Idempotent:
    a current file passes through unchanged.
    """
    from . import state_keys

    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return state_keys.translate(data, "modified_residues")


def leaprcs(plans: list[dict], protein_ff: str) -> list[str]:
    """The AmberTools leaprc that have to be loaded, without repeats and in
    order."""
    out = []
    for p in plans:
        if p.get("policy") != "amber":
            continue
        rc = leaprc_of(p.get("library"), protein_ff)
        if rc and rc not in out:
            out.append(rc)
    return out


def list_all() -> list[dict]:
    """The catalogue, for 'molechestra params --modres'."""
    return [{"codigo": e.code, "nombre": e.name, "padre": e.parent,
             "politica": e.policy, "unidad": e.unit,
             "familias": list(e.families),
             "variantes": [{"nombre": v.name, "carga": v.charge,
                            "descripcion": v.description}
                           for v in e.variants],
             "reactivos": [list(r) for r in e.reactive_atoms],
             "nota": e.note,
             "cita": CITATIONS.get(e.citation) if e.citation else None}
            for e in CATALOGUE]
