"""reactions.py - say WHICH REACTION it is and let molechestra deduce the geometry.

THE PROBLEM
-----------
The reactive geometry is built today with five loose flags (--cof-reactive,
--lig-reactive, --reactive-pair, --nac-triplet, --nac-angle) and every one of
them has to be known. Worse: --lig-reactive asks for the NAME of the ligand atom
(the 'C7' of 3ZDN), which does not exist until 'ligprep' runs RDKit and names
the atoms. That is, to ask for the right geometry you must have run the pipeline
first.

WHAT THIS MODULE DOES
---------------------
`--reaction NAME` describes the CHEMISTRY and everything else follows from it:

  * the donor and the acceptor, which may be
      - an atom of the COFACTOR according to its species (C4N of NADPH, N5 of a
        flavin): it comes from the table in cofactor_aliases.py;
      - an atom of the side chain of a catalytic RESIDUE (Ser OG, Cys SG,
        Lys NZ, Tyr OH), which is looked for in the site or given by hand with
        --catalytic-residue;
      - an atom of the LIGAND, identified by a SMARTS pattern (e.g.
        '[CX3]=[NX3+]' is the iminium carbon). That way there is no need to know
        what it is going to be called.
  * the TRANSFERRED ATOM (the H of the hydride or of the proton), from which the
    NAC angle triplet follows on its own;
  * the default NAC criterion WITH ITS CITATION, so that 'methods' can write it;
  * SECONDARY criteria when the chemistry needs them (in a KRED the hydride is
    not enough: there is also the proton the Tyr gives to the oxygen).

Everything the catalogue decides is a DEFAULT: any explicit flag wins, and where
each thing came from is recorded in state.json.

WHAT IT DOES NOT DO
-------------------
It does not guess in silence. If the SMARTS matches several atoms, or if the
catalytic residue is not unique, it ABORTS and asks for a choice: keeping "the
closest one" would bias the pose selection towards the answer one wants.

The thresholds are those of the literature of each family, not truths: the
4.0 A + 150 degrees of the hydride comes from the Bruice NAC definition, not
from a fit to each enzyme.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Citations (all verified in PubMed on 2026-09-26)                             #
# --------------------------------------------------------------------------- #
CITATIONS: dict[str, str] = {
    "bruice2002": "Bruice TC. A view at the millennium: the efficiency of "
                  "enzymatic catalysis. Acc Chem Res 2002;35:139-148. "
                  "doi:10.1021/ar0001665",
    "dunathan1971": "Dunathan HC. Stereochemical aspects of pyridoxal "
                    "phosphate catalysis. Adv Enzymol Relat Areas Mol Biol "
                    "1971;35:79-134. doi:10.1002/9780470122808.ch3",
    "fraaije2000": "Fraaije MW, Mattevi A. Flavoenzymes: diverse catalysts "
                   "with recurrent features. Trends Biochem Sci "
                   "2000;25:126-132. doi:10.1016/s0968-0004(99)01533-9",
    "burgi1974": "Burgi HB, Dunitz JD, Lehn JM, Wipff G. Stereochemistry of "
                 "reaction paths at carbonyl centres. Tetrahedron "
                 "1974;30:1563-1572. doi:10.1016/S0040-4020(01)90678-7",
    "edmondson2009": "Edmondson DE, Binda C, Wang J, Upadhyay AK, Mattevi A. "
                     "Molecular and mechanistic properties of the "
                     "membrane-bound mitochondrial monoamine oxidases. "
                     "Biochemistry 2009;48:4220-4230. doi:10.1021/bi900413g",
    "kohli1998": "Kohli RM, Massey V. The oxidative half-reaction of Old "
                 "Yellow Enzyme. The role of tyrosine 196. J Biol Chem "
                 "1998;273:32763-32770. doi:10.1074/jbc.273.49.32763",
    "filling2002": "Filling C, Berndt KD, Benach J, et al. Critical residues "
                   "for structure and catalysis in short-chain "
                   "dehydrogenases/reductases. J Biol Chem 2002;277:25677-"
                   "25684. doi:10.1074/jbc.M202160200",
    "cassimjee2015": "Cassimjee KE, Manta B, Himo F. A quantum chemical study "
                     "of the omega-transaminase reaction mechanism. Org Biomol "
                     "Chem 2015;13:8453-8464. doi:10.1039/c5ob00690b",
    "dajnowicz2017": "Dajnowicz S, Johnston RC, Parks JM, et al. Direct "
                     "visualization of critical hydrogen atoms in a pyridoxal "
                     "5'-phosphate enzyme. Nat Commun 2017;8:955. "
                     "doi:10.1038/s41467-017-01060-y",
    "uppenberg1995": "Uppenberg J, Ohrner N, Norin M, et al. Crystallographic "
                     "and molecular-modeling studies of lipase B from Candida "
                     "antarctica reveal a stereospecificity pocket for "
                     "secondary alcohols. Biochemistry 1995;34:16838-16851. "
                     "doi:10.1021/bi00051a035",
    "haeffner1998": "Haeffner F, Norin T, Hult K. Molecular modeling of the "
                    "enantioselectivity in lipase-catalyzed transesterification "
                    "reactions. Biophys J 1998;74:1251-1262. "
                    "doi:10.1016/S0006-3495(98)77839-7",
    "aleku2017": "Aleku GA, France SP, Man H, et al. A reductive aminase from "
                 "Aspergillus oryzae. Nat Chem 2017;9:961-969. "
                 "doi:10.1038/nchem.2782",
    "brazeau2004": "Brazeau BJ, Johnson BJ, Wilmot CM. Copper-containing amine "
                   "oxidases. Biogenesis and catalysis; a structural "
                   "perspective. Arch Biochem Biophys 2004;428:22-31. "
                   "doi:10.1016/j.abb.2004.03.034",
    "golemi2001": "Golemi D, Maveyraud L, Vakulenko S, Samama JP, Mobashery S. "
                  "Critical involvement of a carbamylated lysine in catalytic "
                  "function of class D beta-lactamases. Proc Natl Acad Sci USA "
                  "2001;98:14280-14285. doi:10.1073/pnas.241442898",
    "murakami2000": "Murakami T, Nojiri M, Nakayama H, et al. Post-"
                    "translational modification is essential for catalytic "
                    "activity of nitrile hydratase. Protein Sci "
                    "2000;9:1024-1030. doi:10.1110/ps.9.5.1024",
    "schwede1999": "Schwede TF, Retey J, Schulz GE. Crystal structure of "
                   "histidine ammonia-lyase revealing a novel polypeptide "
                   "modification as the catalytic electrophile. Biochemistry "
                   "1999;38:5355-5361. doi:10.1021/bi982929q",
}


# --------------------------------------------------------------------------- #
# How an atom is named                                                         #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Site:
    """One end of the reaction coordinate.

    `where` says WHERE to look for it:
      'cofactor' -> `atom` is the name in the cofactor, or None = the reactive
                    atom the cofactor_aliases table assigns to the species;
      'ligando'  -> `smarts` identifies the atom (index `smarts_idx` of the
                    match);
      'residuo'  -> `residue` is the amino acid code (SER, TYR, CYS, LYS) and
                    `atom` the side chain one.
    """
    where: str
    atom: str | None = None
    smarts: str | None = None
    smarts_idx: int = 0
    residue: str | None = None
    role: str = ""
    description: str = ""

    def __post_init__(self):
        if self.where not in ("cofactor", "ligando", "residuo"):
            raise ValueError(f"invalid where: {self.where}")


@dataclass(frozen=True)
class Criterion:
    """A geometric criterion with a name, a threshold and a citation."""
    name: str
    donor: Site
    acceptor: Site
    transferred: Site | None = None   # the atom that travels (H), for the angle
    cutoff: float = 4.0
    angle: tuple[float, float] | None = None
    citation: str | None = None
    note: str = ""
    main: bool = True


@dataclass(frozen=True)
class Reaction:
    name: str
    description: str
    families: tuple[str, ...]
    criteria: tuple[Criterion, ...]
    expected_cofactor: tuple[str, ...] = ()   # accepted CCD codes
    expected_modres: tuple[str, ...] = ()     # modified residues it needs
    face: bool = False                        # does measuring the face make sense?
    note: str = ""
    citation: str | None = None
    alias: tuple[str, ...] = field(default_factory=tuple)

    @property
    def main(self) -> Criterion:
        return self.criteria[0]


# shorthands
def _cof(atom=None, role="", desc=""):
    return Site("cofactor", atom=atom, role=role, description=desc)


def _lig(smarts, idx=0, role="", desc=""):
    return Site("ligando", smarts=smarts, smarts_idx=idx, role=role,
                 description=desc)


def _res(residue, atom, role="", desc=""):
    return Site("residuo", residue=residue, atom=atom, role=role,
                 description=desc)


#: the classic NAC threshold for hydride transfer: distance <= 4 A and an almost
#: linear donor-H...acceptor angle. Bruice 2002.
HYDRIDE = {"cutoff": 4.0, "angle": (150.0, 180.0), "citation": "bruice2002"}

CATALOGUE: tuple[Reaction, ...] = (
    Reaction(
        "imine-reduction",
        "Reduction of an iminium by a hydride from the C4 of the nicotinamide",
        ("imine reductases (IRED)", "reductive aminases (RedAm)",
         "cyclic imine reductases"),
        expected_cofactor=("NDP", "NAI"),
        face=True,
        criteria=(
            Criterion("hydride",
                     _cof("C4N", "hydride donor",
                          "C4 of the reduced nicotinamide"),
                     _lig("[CX3]=[NX3+,NX2]", 0, "iminium carbon",
                          "the sp2 C of the C=N(+)"),
                     transferred=_cof("H4N", "pro-R/pro-S hydride"),
                     note="The H that is transferred is one of the two on the "
                          "C4N; molechestra picks it by geometry, not by name (the "
                          "names differ between the CCD and the Ryde "
                          "parameters).",
                     **HYDRIDE),),
        note="It is the reaction of the original IRED project (5G6R). The face "
             "that is attacked decides the enantiomer of the product: with "
             "--nac-face it is measured and pro-R is separated from pro-S.",
        citation="aleku2017",
        alias=("ired", "redam", "reductive-amination", "iminio")),

    Reaction(
        "ketoreduction",
        "Reduction of a carbonyl by a hydride from the nicotinamide, with the "
        "proton of the catalytic Tyr",
        ("ketoreductases (KRED)", "alcohol dehydrogenases (ADH)",
         "short-chain dehydrogenases (SDR)"),
        expected_cofactor=("NDP", "NAI"),
        face=True,
        criteria=(
            Criterion("hydride",
                     _cof("C4N", "hydride donor"),
                     _lig("[CX3]=[OX1]", 0, "carbonyl carbon"),
                     transferred=_cof("H4N", "hydride"),
                     **HYDRIDE),
            Criterion("proton-tyr",
                     _res("TYR", "OH", "general acid",
                          "the Tyr of the Ser-Tyr-Lys triad of the SDR"),
                     _lig("[CX3]=[OX1]", 1, "carbonyl oxygen"),
                     transferred=_res("TYR", "HH", "proton"),
                     cutoff=3.5, angle=(140.0, 180.0), citation="filling2002",
                     main=False,
                     note="Without this proton the reaction does not close: "
                          "the alkoxide the hydride leaves has to be "
                          "protonated. It is measured separately because it "
                          "can fail with the hydride in good shape."),),
        note="Both criteria have to hold AT THE SAME TIME. A good hydride with "
             "the Tyr far away is an unproductive binding mode, and looking "
             "only at the hydride distance it seems a good one.",
        citation="filling2002",
        alias=("kred", "adh", "carbonyl-reduction", "sdr")),

    Reaction(
        "ene-reduction",
        "Asymmetric reduction of an activated alkene: hydride from the N5 of "
        "the flavin to Cbeta and proton from the Tyr to Calpha",
        ("ene reductases (ERED)", "Old Yellow Enzyme (OYE)",
         "12-oxophytodienoate reductases"),
        expected_cofactor=("FMN", "FNR", "FAD", "FDA"),
        face=True,
        criteria=(
            Criterion("hydride",
                     _cof("N5", "hydride donor",
                          "N5 of the reduced flavin"),
                     _lig("[CX3]=[CX3][CX3]=[OX1]", 1,
                          "Cbeta of the conjugated system"),
                     transferred=_cof("HN5", "hydride"),
                     citation="kohli1998", **{k: v for k, v in HYDRIDE.items()
                                          if k != "citation"}),
            Criterion("proton-tyr",
                     _res("TYR", "OH", "general acid",
                          "Tyr196 in OYE1"),
                     _lig("[CX3]=[CX3][CX3]=[OX1]", 0, "Calpha"),
                     transferred=_res("TYR", "HH", "proton"),
                     cutoff=3.5, angle=(140.0, 180.0), citation="kohli1998",
                     main=False),),
        note="The addition is TRANS: the hydride and the proton come in from "
             "opposite faces, and the stereochemistry follows from that. That "
             "is why it is worth measuring both criteria and the face.",
        citation="kohli1998",
        alias=("ered", "oye", "alkene-reduction")),

    Reaction(
        "amine-oxidation-flavin",
        "Oxidation of an amine by a flavin: the Calpha-H of the amine goes to "
        "the N5",
        ("monoamine oxidases (MAO-N, MAO-A/B)", ("amino acid oxidases "
         "(DAAO, LAAO)"), "putrescine oxidase", "amine oxidase flavoenzymes"),
        expected_cofactor=("FAD", "FDA", "FMN", "FNR"),
        criteria=(
            Criterion("hydride",
                     _lig("[CX4;H1,H2][NX3,NX4+]", 0,
                          "Calpha of the amine (the one that loses the "
                          "hydride)"),
                     _cof("N5", "hydride acceptor"),
                     transferred=_lig("[CX4;H1,H2][NX3,NX4+]", 0,
                                      "H of the Calpha"),
                     citation="edmondson2009",
                     **{k: v for k, v in HYDRIDE.items() if k != "citation"}),),
        note="It is the reaction of 3ZDN (MAO-N). The mechanism is debated "
             "(hydride against polar nucleophilic), but the PRODUCTIVE "
             "GEOMETRY is the same: Calpha-H pointing at the N5. The atom that "
             "travels is the H of the Calpha, so the triplet is "
             "Calpha:H:N5 and the angle is measured at the H.",
        citation="edmondson2009",
        alias=("mao", "maon", "amine-oxidase", "daao")),

    Reaction(
        "transamination",
        "PLP-dependent transamination: the Calpha-H of the external aldimine "
        "is lost to the catalytic Lys",
        ("amine transaminases (ATA, omega-TA)", "aminotransferases",
         "branched-chain transaminases"),
        expected_modres=("LLP",),
        criteria=(
            Criterion("transimination",
                     _lig("[NX3;H2,H1;!$(NC=O)]", 0,
                          "N of the substrate amine"),
                     Site("residuo", residue="LLP", atom="C4'",
                           role="electrophile (C4' of the PLP)"),
                     cutoff=4.0, angle=(90.0, 130.0), citation="cassimjee2015",
                     note="Step 1: the amine attacks the C4' and displaces the "
                          "Lys. The angle is the Burgi-Dunitz one for attack "
                          "on a C=N, not that of a hydride."),
            Criterion("deprotonation-calpha",
                     _lig("[CX4;H1][NX3;H2,H1]", 0,
                          "Calpha of the substrate"),
                     Site("residuo", residue="LLP", atom="NZ",
                           role="general base (the released Lys)"),
                     cutoff=4.0, angle=(150.0, 180.0), citation="cassimjee2015",
                     main=False,
                     note="Step 2 and rate determining: the Lys takes the "
                          "proton off the Calpha. It requires the external "
                          "aldimine ALREADY formed, which the MD of the "
                          "Michaelis complex does not have."),),
        note="CAREFUL: in the Michaelis complex the PLP is an INTERNAL aldimine "
             "(LLP, bound to the Lys) and the substrate is still loose. The "
             "useful criterion there is the attack on the C4'. The "
             "deprotonation step needs a system with the external aldimine, "
             "which has to be built separately. Attack angle after Dunathan: "
             "the bond that breaks ends up perpendicular to the plane of the "
             "ring.",
        citation="cassimjee2015",
        alias=("ata", "omega-ta", "aminotransferase", "plp")),

    Reaction(
        "ser-hydrolase",
        "Attack of the catalytic Ser on the carbonyl carbon (Ser-His-Asp/Glu "
        "triad)",
        ("lipases (CALB, TLL)", "esterases", "serine proteases",
         "cutinases", "amidases"),
        criteria=(
            Criterion("attack-ser",
                     _res("SER", "OG", "nucleophile"),
                     _lig("[CX3](=[OX1])[OX2,NX3]", 0,
                          "ester or amide carbon"),
                     cutoff=3.5, angle=(95.0, 125.0), citation="burgi1974",
                     note="Burgi-Dunitz angle (~107 degrees): the nucleophile "
                          "attacks from above the carbonyl plane, NOT in a "
                          "straight line. That is why the range is 95-125 and "
                          "not 150-180."),
            Criterion("his-ser",
                     _res("HIS", "NE2", "general base"),
                     _res("SER", "OG", "nucleophile"),
                     cutoff=3.5, angle=None, main=False,
                     note="The His has to be in position to take the proton "
                          "off the Ser. If it moves away, the triad is broken "
                          "even if the substrate is well placed."),),
        note="The enantioselectivity of these enzymes is modelled with the "
             "tetrahedral intermediate and the oxyanion hole, not with the "
             "Michaelis complex; what molechestra measures is the attack geometry, "
             "which is an approximation.",
        citation="haeffner1998",
        alias=("lipase", "esterase", "calb", "serine-hydrolase")),

    Reaction(
        "cys-nucleophile",
        "Attack of the catalytic Cys on the electrophilic carbon",
        ("nitrilases", "cysteine proteases (papain)",
         "cysteine amidases", "Cys haloalkane dehalogenases"),
        criteria=(
            Criterion("attack-cys",
                     _res("CYS", "SG", "nucleophile (thiolate)"),
                     _lig("[CX2]#[NX1],[CX3](=[OX1])[NX3]", 0,
                          "nitrile or amide carbon"),
                     cutoff=4.0, angle=(95.0, 125.0), citation="burgi1974"),),
        note="The real nucleophile is the THIOLATE: if the catalytic Cys is "
             "not set as CYM, the MD starts with the wrong species "
             "(--res-state A:170=CYM).",
        alias=("nitrilase", "cysteine-protease", "papain")),

    Reaction(
        "amine-oxidation-tpq",
        "Oxidation of an amine by topaquinone (copper amine oxidases)",
        ("copper amine oxidases (CAO)", "lysyl oxidases"),
        expected_modres=("TPQ",),
        criteria=(
            Criterion("attack-amine",
                     _lig("[NX3;H2][CX4]", 0, "N of the amine"),
                     Site("residuo", residue="TPQ", atom="C5",
                           role="electrophile (C5 of the quinone)"),
                     cutoff=4.0, angle=(95.0, 125.0), citation="brazeau2004",
                     note="Transamination mechanism: the amine attacks the C5 "
                          "and forms a Schiff base."),),
        citation="brazeau2004",
        alias=("cao", "copper-amine-oxidase", "tpq")),

    Reaction(
        "ammonia-lyase-mio",
        "Elimination of ammonia with the MIO electrophile",
        ("phenylalanine ammonia lyase (PAL)", "tyrosine ammonia lyase (TAL)",
         "histidine ammonia lyase (HAL)", "MIO aminomutases"),
        expected_modres=("MDO",),
        criteria=(
            Criterion("attack-mio",
                     _lig("[NX3;H2][CX4]", 0, "N of the substrate"),
                     Site("residuo", residue="MDO", atom="CB2",
                           role="electrophile (methylidene of the MIO)"),
                     cutoff=4.0, angle=(95.0, 125.0), citation="schwede1999"),),
        citation="schwede1999",
        alias=("pal", "tal", "hal", "mio")),

    Reaction(
        "hydrolase-kcx",
        "Activation of the water by the carbamylated Lys",
        ("class D beta-lactamases (OXA)", "urease", "phosphotriesterase"),
        expected_modres=("KCX",),
        criteria=(
            Criterion("base-kcx",
                     Site("residuo", residue="KCX", atom="OQ1",
                           role="general base (carbamate)"),
                     _res("SER", "OG", "nucleophile"),
                     cutoff=3.5, angle=None, citation="golemi2001"),),
        note="In urease and phosphotriesterase the carbamate coordinates "
             "metals: without a bonded model of the metal the site is not well "
             "described.",
        citation="golemi2001",
        alias=("oxa", "class-d-betalactamase")),

    Reaction(
        "nitrile-hydratase",
        "Hydration of a nitrile at the Fe/Co centre with modified Cys",
        ("nitrile hydratases (NHase)",),
        expected_modres=("CSD", "CSO"),
        criteria=(
            Criterion("attack-nitrile",
                     Site("residuo", residue="CSO", atom="OD",
                           role="nucleophile/activator"),
                     _lig("[CX2]#[NX1]", 0, "nitrile carbon"),
                     cutoff=4.0, angle=(95.0, 125.0), citation="murakami2000"),),
        note="The metal centre is NOT supported with a bonded model: whatever "
             "geometry comes out has to be looked at with suspicion.",
        citation="murakami2000",
        alias=("nhase",)),
)

BY_NAME: dict[str, Reaction] = {}
for _r in CATALOGUE:
    BY_NAME[_r.name] = _r
    for _a in _r.alias:
        BY_NAME[_a] = _r

NAMES = tuple(r.name for r in CATALOGUE)


def lookup(name: str | None) -> Reaction | None:
    if not name:
        return None
    return BY_NAME.get(str(name).strip().lower())


def require(name: str) -> Reaction:
    r = lookup(name)
    if r is None:
        raise PreflightError(
            f"--reaction '{name}' is not in the catalogue.\n"
            f"  Reactions: {', '.join(NAMES)}.\n"
            "  The detail of each one (atoms, thresholds, citations): "
            "'molechestra params --reactions'.\n"
            "  If your chemistry is not there, do not pass --reaction and give "
            "the atoms by hand with "
            "--cof-reactive/--lig-reactive/--reactive-pair.")
    return r


# --------------------------------------------------------------------------- #
# Resolving against a concrete system                                          #
# --------------------------------------------------------------------------- #
def match_smarts(smiles: str, smarts: str, idx: int, *, label: str) -> int:
    """Index (in the order of the SMILES) of the atom the pattern marks.

    It aborts if there is no match or if it matches DIFFERENT atoms: picking one
    in silence (the first, the closest) biases everything that comes after.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise StageError(f"[{label}] the SMILES is not valid: {smiles}")
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:                                   # pragma: no cover
        raise StageError(f"[{label}] invalid SMARTS in the catalogue: "
                         f"{smarts}")
    matches = mol.GetSubstructMatches(pattern, uniquify=True)
    if not matches:
        raise StageError(
            f"[{label}] the reaction expects a '{smarts}' group in the "
            f"ligand and the SMILES does not have it: {smiles}\n"
            "  It may be that the chosen reaction is not the one of this "
            "substrate, or that the reactive species is missing (e.g. the "
            "protonated iminium instead of the amine).\n"
            "  Way out: do not pass --reaction and give the atom with "
            "--lig-reactive.")
    atoms = {m[idx] for m in matches}
    if len(atoms) > 1:
        detail = ", ".join(
            f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}" for i in sorted(atoms))
        raise StageError(
            f"[{label}] the '{smarts}' group appears {len(atoms)} times in "
            f"the ligand (atoms {detail}): molechestra does not choose for you.\n"
            "  Pass the atom with --lig-reactive INDEX (RDKit index, in the "
            "order of the SMILES).")
    return atoms.pop()


def cofactor_atom(site: Site, cof_resname: str | None) -> str | None:
    """Name of the cofactor atom: the one from the catalogue, or that of the
    species."""
    if site.atom:
        return site.atom
    if not cof_resname:
        return None
    from . import cofactor_aliases as ca
    e = ca.lookup(cof_resname)
    return e.reactive if e else None


def check_cofactor(r: Reaction, cof_resname: str | None) -> None:
    """Warns if the cofactor is not one of those that reaction uses."""
    if not r.expected_cofactor:
        if cof_resname:
            LOG.info("reaction: '%s' does not depend on a cofactor; the %s "
                     "there is in the system is treated as part of the "
                     "receptor.", r.name, cof_resname)
        return
    if not cof_resname:
        raise PreflightError(
            f"--reaction {r.name} needs a cofactor "
            f"({', '.join(r.expected_cofactor)}) and the system is apo.\n"
            "  If the cofactor is there but under another resname, pass it "
            "with --cofactor-resname.")
    from . import cofactor_aliases as ca
    e = ca.lookup(cof_resname)
    code = e.code if e else cof_resname.upper()
    if code not in r.expected_cofactor:
        expected = ", ".join(r.expected_cofactor)
        raise PreflightError(
            f"--reaction {r.name} goes with {expected} and the cofactor of "
            f"the system is {code}"
            + (f" ({e.name})" if e else "") + ".\n"
            "  Careful with the REDOX STATE: to reduce you need the REDUCED "
            "cofactor (NDP = NADPH, not NAP = NADP+; reduced FDA/FNR, not "
            "FAD/FMN).\n"
            "  If it is on purpose, do not pass --reaction and give the atoms "
            "by hand.")


def check_modres(r: Reaction, present: set) -> None:
    """Warns if the modified residue the reaction needs is missing."""
    if not r.expected_modres:
        return
    if not (set(r.expected_modres) & {str(x).upper() for x in present}):
        LOG.warning(
            "reaction: '%s' takes place on %s and the structure does not have "
            "it (modified residues detected: %s). If the cofactor is there as "
            "a loose molecule (PLP not bound to the Lys, for instance), the "
            "geometry that is measured is NOT that of the mechanism.", r.name,
            "/".join(r.expected_modres), ", ".join(sorted(present)) or "-")


def describe(r: Reaction) -> str:
    """One line per criterion, for the log and for 'methods'."""
    out = []
    for c in r.criteria:
        ang = (f", angle {c.angle[0]:.0f}-{c.angle[1]:.0f} degrees"
               if c.angle else "")
        out.append(f"{c.name}: {_txt(c.donor)} -> {_txt(c.acceptor)} "
                   f"(<= {c.cutoff:.1f} A{ang})")
    return "; ".join(out)


def _txt(s: Site) -> str:
    if s.where == "cofactor":
        return f"cofactor@{s.atom or '(reactive atom of the species)'}"
    if s.where == "residuo":
        return f"{s.residue}@{s.atom}"
    return f"ligand[{s.smarts}][{s.smarts_idx}]"


def list_all() -> list[dict]:
    """The catalogue, for 'molechestra params --reactions'."""
    return [{"nombre": r.name, "descripcion": r.description,
             "familias": list(r.families), "alias": list(r.alias),
             "cofactor": list(r.expected_cofactor),
             "modres": list(r.expected_modres), "cara": r.face,
             "criterios": [{"nombre": c.name, "donante": _txt(c.donor),
                            "aceptor": _txt(c.acceptor), "cutoff": c.cutoff,
                            "angulo": list(c.angle) if c.angle else None,
                            "principal": c.main, "nota": c.note,
                            "cita": CITATIONS.get(c.citation) if c.citation else None}
                           for c in r.criteria],
             "nota": r.note,
             "cita": CITATIONS.get(r.citation) if r.citation else None}
            for r in CATALOGUE]


# --------------------------------------------------------------------------- #
# Resolution against the system: from the reaction to concrete atoms           #
# --------------------------------------------------------------------------- #
#: radius (A) around the centre of the site where the catalytic residues the
#: reaction asks for are looked for
SITE_RADIUS = 12.0


def parse_catalytic(spec: str | None) -> dict[str, tuple]:
    """'TYR=A:152,HIS=A:224' -> {'TYR': ('A', 152)}. Also a bare 'A:152' if the
    reaction asks for a single residue."""
    out: dict[str, tuple] = {}
    for tok in str(spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            code, loc = tok.split("=", 1)
            code = code.strip().upper()
        else:
            code, loc = "*", tok
        try:
            ch, num = loc.split(":")
            out[code] = (ch.strip(), int(num))
        except ValueError:
            raise PreflightError(
                f"--catalytic-residue is malformed: '{tok}'. Format "
                "'TYR=A:152' (or 'A:152' if the reaction asks for one only).")
    return out


def _candidates(atoms, code: str, atom: str, center, radius: float):
    """Residues `code` with the atom `atom` closer than `radius` to the
    centre."""
    import math
    out = []
    for at in atoms:
        if at.resname != code or at.name != atom:
            continue
        d = math.dist((at.x, at.y, at.z), center)
        if d <= radius:
            out.append(((at.chain, at.resseq), round(d, 2)))
    return sorted(out, key=lambda x: x[1])


#: the AMBER protonation states that are still the same amino acid
EQUIVALENTS = {"HIS": ("HIS", "HID", "HIE", "HIP"),
                "CYS": ("CYS", "CYM", "CYX"),
                "ASP": ("ASP", "ASH"), "GLU": ("GLU", "GLH"),
                "LYS": ("LYS", "LYN"), "TYR": ("TYR",), "SER": ("SER",)}

#: difference (A) below which two candidates for catalytic residue are
#: considered tied: there molechestra does not choose
TIE = 2.0


def resolve_site(s: Site, ctx, *, center, atoms, smiles, cof_resname,
                   requested: dict, radius: float) -> dict:
    """A Site -> {"tipo", plus whatever is needed to build the mask}.

    What the user has already given on the console is NOT deduced again: that is
    what makes it possible to use --reaction on a substrate where the pattern is
    ambiguous, giving only that atom by hand.
    """
    a = ctx.args
    if s.where == "cofactor":
        auto = getattr(a, "_reaction_auto", set())
        given = getattr(a, "cof_reactive", None)
        if given:
            return {"tipo": "cofactor", "atomo": str(given), "rol": s.role,
                    "resname": cof_resname,
                    "origen": ("--reaction" if "cof_reactive" in auto
                               else "--cof-reactive")}
        name = cofactor_atom(s, cof_resname)
        if not name:
            raise PreflightError(
                f"I do not know which cofactor atom is the "
                f"{s.role or 'reactive one'} for this reaction; pass it with "
                "--cof-reactive.")
        return {"tipo": "cofactor", "atomo": name, "rol": s.role,
                "resname": cof_resname}
    if s.where == "ligando":
        auto = getattr(a, "_reaction_auto", set())
        origin = ("--reaction" if "lig_reactive" in auto
                  else "--lig-reactive")
        given = getattr(a, "lig_reactive", None)
        if given is not None:
            txt = str(given)
            if txt.lstrip("+-").isdigit():
                return {"tipo": "ligando", "indice": int(txt),
                        "smarts": s.smarts, "rol": s.role, "origen": origin}
            # it is an atom NAME (C7): there is no index yet -the names are put
            # in by 'ligprep'-, so the name is stored and that is that
            return {"tipo": "ligando", "nombre": txt, "smarts": s.smarts,
                    "rol": s.role, "origen": origin}
        idx = match_smarts(smiles, s.smarts, s.smarts_idx, label="reaction")
        return {"tipo": "ligando", "indice": idx, "smarts": s.smarts,
                "rol": s.role}
    # residue
    code = s.residue
    from . import modres as _modres
    is_modified = code in _modres.BY_CODE
    req = requested.get(code)
    if req is None and list(requested) == ["*"]:
        req = requested["*"]
    if req:
        return {"tipo": "residuo", "resname": code, "atomo": s.atom,
                "chain": req[0], "resseq": req[1], "rol": s.role,
                "origen": "--catalytic-residue"}
    resnames = (code,) if is_modified else EQUIVALENTS.get(code,
                                                               (code,))
    cands: list = []
    for n in resnames:
        cands += _candidates(atoms, n, s.atom, center, radius)
    cands.sort(key=lambda x: x[1])
    if not cands:
        raise PreflightError(
            f"[reaction] the reaction needs a {code}@{s.atom} "
            f"({s.role}) and there is none closer than {radius:.0f} A to the "
            f"centre of the site.\n"
            f"  Pass it by hand: --catalytic-residue {code}=CHAIN:NUMBER.")
    if len(cands) > 1 and cands[1][1] - cands[0][1] < TIE:
        detail = ", ".join(f"{code}{c[0][1]} ({c[1]} A)" for c in cands[:4])
        raise PreflightError(
            f"[reaction] there are several {code} near the site and I do not "
            f"know which one is the catalytic one: {detail}.\n"
            f"  Choose it: --catalytic-residue {code}=CHAIN:NUMBER.\n"
            "  molechestra does NOT keep the closest one on purpose: choosing the "
            "catalytic residue wrongly invalidates everything measured "
            "afterwards.")
    (ch, num), d = cands[0]
    if is_modified:
        LOG.info("reaction: %s@%s = %s:%d (at %.1f A from the centre)", code,
                 s.atom, ch, num, d)
    else:
        runner_up = f"{cands[1][1]} A" if len(cands) > 1 else "there is no other"
        LOG.warning(
            "reaction: %s%d of chain %s was chosen as the %s (%s@%s, at "
            "%.1f A from the centre; the next candidate: %s). CHECK IT, and if "
            "it is not that one: --catalytic-residue %s=%s:%d.", code, num,
            ch, s.role or "catalytic residue", code, s.atom, d, runner_up,
            code, ch, num)
    return {"tipo": "residuo", "resname": code, "atomo": s.atom,
            "chain": ch, "resseq": num, "rol": s.role, "dist_centro": d,
            "origen": "auto"}


def resolve_early(ctx, cof_resname: str | None,
                      cof_species: str | None = None) -> list[str]:
    """What can be known BEFORE having the centre of the box: the cofactor atom
    (it comes from the species) and the ligand one (it comes from the SMARTS).

    It has to run before 'separate' centres the box, because the atom that
    centres it is precisely the reactive atom of the cofactor: in a flavin it is
    N5 and the molechestra default is C4N (the NADPH one), so without this 3ZDN
    aborted asking for --center-atom N5 by hand.
    """
    a = ctx.args
    r = require(a.reaction)
    species = cof_species or cof_resname
    check_cofactor(r, species)
    auto: set = set()
    filled_in = []
    for c in r.criteria:
        for s in (c.donor, c.acceptor):
            if s.where == "cofactor" and getattr(a, "cof_reactive", None) is None:
                name = cofactor_atom(s, species)
                if name:
                    a.cof_reactive = name
                    auto.add("cof_reactive")
                    filled_in.append(f"--cof-reactive {name}")
            elif (s.where == "ligando"
                    and getattr(a, "lig_reactive", None) is None
                    and getattr(a, "smiles", None)):
                idx = match_smarts(a.smiles, s.smarts, s.smarts_idx,
                                   label="reaction")
                a.lig_reactive = str(idx)
                auto.add("lig_reactive")
                filled_in.append(f"--lig-reactive {idx} (SMARTS {s.smarts})")
        if filled_in:
            break              # only the main criterion sets the defaults
    # the atom that centres the docking box: the reactive atom of the cofactor
    if (getattr(a, "cof_reactive", None)
            and getattr(a, "center_atom", None) is None
            and (getattr(a, "center_on", None) in (None, "cofactor"))):
        a.center_atom = a.cof_reactive
        auto.add("center_atom")
        filled_in.append(f"--center-atom {a.cof_reactive}")
    a._reaction_auto = auto
    return filled_in


def resolve(ctx, *, center, atoms, cof_resname, present_modres,
             cof_species: str | None = None) -> dict:
    """Resolves the reaction against this system. Returns what goes into
    reaction.json (and from there to placepose, analyze and methods).

    The keyword names (`centro` = centre of the site, `atomos` = protein
    atoms, `modres_presentes`, `cof_especie`) are still Spanish because
    's01_separate' passes them by name."""
    a = ctx.args
    r = require(a.reaction)
    # `cof_especie` is the CCD code (FAD) and `cof_resname` the name the
    # cofactor has IN THE SYSTEM, which with a covalent adduct is that of the
    # adduct. The chemical consistency is checked against the species.
    check_cofactor(r, cof_species or cof_resname)
    check_modres(r, present_modres)
    smiles = getattr(a, "smiles", None)
    requested = parse_catalytic(getattr(a, "catalytic_residue", None))
    radius = max(float(getattr(a, "site_radius", None) or 0.0), SITE_RADIUS)

    criteria_out = []
    for c in r.criteria:
        try:
            d = resolve_site(c.donor, ctx, center=center, atoms=atoms,
                               smiles=smiles, cof_resname=cof_resname,
                               requested=requested, radius=radius)
            ac = resolve_site(c.acceptor, ctx, center=center, atoms=atoms,
                                smiles=smiles, cof_resname=cof_resname,
                                requested=requested, radius=radius)
        except (PreflightError, StageError) as e:
            if c.main:
                raise
            LOG.warning("reaction: the secondary criterion '%s' could not be "
                        "resolved and is SKIPPED (%s)", c.name, e)
            continue
        criteria_out.append({"nombre": c.name, "donante": d, "aceptor": ac,
                          "cutoff": c.cutoff,
                          "angulo": list(c.angle) if c.angle else None,
                          "transferido": (c.transferred.role
                                          if c.transferred else None),
                          "principal": c.main,
                          "cita": CITATIONS.get(c.citation) if c.citation else None,
                          "nota": c.note})
    info = {"reaccion": r.name, "descripcion": r.description,
            "criterios": criteria_out, "cara": r.face,
            "cita": CITATIONS.get(r.citation) if r.citation else None}
    LOG.info("reaction: '%s' -> %s", r.name, describe(r))
    return info


def apply_to_args(info: dict, args) -> list[str]:
    """Fills in --cof-reactive / --lig-reactive from the resolved reaction.
    The console ALWAYS wins. Returns what it filled in, for the log."""
    if not info or not info.get("criterios"):
        return []
    main_crit = info["criterios"][0]
    filled_in = []
    for end in ("donante", "aceptor"):
        s = main_crit[end]
        if s["tipo"] == "cofactor" and getattr(args, "cof_reactive", None) is None:
            args.cof_reactive = s["atomo"]
            filled_in.append(f"--cof-reactive {s['atomo']}")
        elif (s["tipo"] == "ligando" and "indice" in s
                and getattr(args, "lig_reactive", None) is None):
            args.lig_reactive = str(s["indice"])
            filled_in.append(f"--lig-reactive {s['indice']} "
                          f"(SMARTS {s['smarts']})")
    return filled_in


def mask(s: dict, *, lig_resname: str, cof_resname: str | None,
            ligand_atom_names: list | None = None,
            prmtop_number=None) -> str | None:
    """A resolved site -> 'RES@ATOM' (or ':N@ATOM'), the way --reactive-pair
    expects it.

    F59: a resolved RESIDUE (chain + number) goes as ':N@ATOM', with N its
    number in the prmtop (`numero_prmtop(chain, resseq)`). Because 'SER@OG'
    expanded to ALL the Ser of the protein (and an LLP to both copies of a
    dimer): 'separate' chooses the catalytic residue carefully and 'analyze'
    used to throw that choice away."""
    if s["tipo"] == "cofactor":
        # with a COVALENT cofactor the resname left in the prmtop is that of the
        # adduct (FHI...), not that of the loose cofactor: the resolved one wins
        res = s.get("resname") or cof_resname
        return f"{res}@{s['atomo']}" if res else None
    if s["tipo"] == "residuo":
        if prmtop_number and s.get("chain") is not None and s.get("resseq"):
            n = prmtop_number(s["chain"], int(s["resseq"]))
            if n:
                return f":{n}@{s['atomo']}"
        return f"{s['resname']}@{s['atomo']}"
    if s.get("nombre"):
        return f"{lig_resname}@{s['nombre']}"
    if ligand_atom_names is None or "indice" not in s:
        return None
    i = s["indice"]
    if i >= len(ligand_atom_names):
        return None
    return f"{lig_resname}@{ligand_atom_names[i]}"
