"""covalent.py - cofactors covalently bound to the chain.

THE CASE
--------
In many oxidases the flavin is NOT simply wedged into the site: it is bound by a
covalent bond to a residue. The real cases:

  * **8alpha-N3-histidyl-FAD**: the 8alpha methyl of the isoalloxazine ring
    bound to the NE2 (or the ND1) of a His. Vanillyl alcohol oxidase, MAO-B,
    cholesterol oxidase, fructose dehydrogenase.
  * **8alpha-S-cysteinyl-FAD**: the same methyl bound to the SG of a Cys.
    Mammalian monoamine oxidase A/B.
  * **6-S-cysteinyl-FAD**: through the C6 of the ring, not through the methyl.
    Trimethylamine dehydrogenase.
  * **Bicovalent** (both at once, 8alpha-His + 6-Cys): berberine bridge
    enzyme, glucooligosaccharide oxidase, aclacinomycin oxidase.
  * **Lipoyl-Lys and biotinyl-Lys**: the amide between lipoic acid (or biotin)
    and the NZ of a Lys. Pyruvate dehydrogenase complexes, carboxylases.
  * **Phosphopantetheine-Ser**: in the acyl carrier proteins.
  * **Bilins** (phycoerythrobilin, phycourobilin, 15,16-dihydrobiliverdin):
    a thioether between the SG of a Cys and the exocyclic C3' of ring A, and in
    the doubly linked ones of the phycoerythrins a SECOND one on the C18' of
    ring D. Phycobiliproteins and cryptophyte antenna complexes. Two things set
    them apart from the flavins: both bonds go to a Cys-SG, so which residue is
    merged has to be declared and not left to the order of the file, and the
    bonds are ADDITIONS across a double bond rather than substitutions (see
    `saturate`).

Treating it as a loose cofactor is a big physical mistake: the cofactor can
float away, and the residue is left with a hydrogen it does not have.

THE DESIGN DECISION: ONE SINGLE UNIT
------------------------------------
A covalent bond between two tleap units can be made in two ways:

  (a) two separate units + `bond mol.123.NE2 mol.901.C8M`. It is what is done
      with disulfide bridges. **Problem**: the parameters of the junction (the
      NE2-C8M bond, the angles and the dihedrals that pass through it) exist
      nowhere, and `parmchk2` CANNOT generate them because it never sees the two
      molecules together. They would have to be written by hand, or worse, tleap
      would be left to take them by analogy without warning.

  (b) **one single unit** that contains the residue AND the cofactor. The
      junction is INSIDE the molecule, so the charges are computed on the real
      species and `parmchk2` generates the junction parameters like those of any
      other bond.

molechestra does (b). The adduct goes through the same machinery as a modified amino
acid (`modres_param.py`): ACE/NME caps with the real neighbours, backbone
retyped to ff14SB, side chain -which here includes the whole cofactor- with
GAFF2/ABCG2, filtered `parmchk2` and a `.lib` with head and tail. For the rest
of the pipeline it is a large residue of the protein.

Consequences to keep in mind, which molechestra states on the console:
  * the cofactor stops being a separate molecule: it is NOT extracted to
    cof_<chain>.pdb, it is not parameterised separately and it cannot be reused
    from the cofactor library (the new entry is that of the ADDUCT, which
    depends on the residue);
  * the `analyze` masks are those of the adduct: `FAH@N5`, not `FAD@N5`;
  * the charge calculation is over ~110 atoms, that is, minutes of sqm the first
    time. After that it comes out of the library.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Catalogue of known linkages                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Linkage:
    """A known way of linking a cofactor to a residue."""
    name: str
    cofactor: tuple[str, ...]     #: CCD codes of the cofactor
    cof_atom: str                #: cofactor atom that makes the bond
    residue: tuple[str, ...]      #: amino acids that make it
    res_atom: tuple[str, ...]    #: residue atoms that make the bond
    resname: str                  #: resname of the adduct (tleap unit)
    families: tuple[str, ...] = ()
    note: str = ""
    citation: str | None = None
    #: further VERIFIED references, for the ones a single `citation` does not
    #: cover. They go to `methods` next to the main one.
    support: tuple[str, ...] = ()
    #: neighbours of `cof_atom` whose DOUBLE bond this linkage adds across and
    #: leaves SINGLE (see `saturate`). DECLARED per entry, never inferred: on
    #: the 6-S-cysteinyl-flavin the S lands on an aromatic carbon and the
    #: attachment is a substitution that takes an H away, not an addition.
    saturates: tuple[str, ...] = ()
    #: in a BIcovalent adduct, the residue of this linkage is the one left as a
    #: SEPARATE unit. Only needed when both bonds go to the same kind of
    #: residue and `SECOND` cannot tell them apart (a bilin: Cys-SG twice).
    prefer_apart: bool = False
    #: resname of the BIcovalent adduct of this family (the unit that holds the
    #: cofactor and the residue it is merged with)
    bicovalent_resname: str = "FBC"


#: Citations VERIFIED against PubMed. Project rule: no unverified reference goes
#: in here, because `molechestra methods` pours them into a publishable methods
#: section.
#: (2026-09-26: the Mewies review covers the five modes of covalent flavin
#: attachment, which is what this catalogue needs. For lipoyl-Lys and
#: biotinyl-Lys none was verified: those entries go WITHOUT a citation, not with
#: a half-checked one.)
CITATIONS: dict[str, str] = {
    "mewies1998": "Mewies M, McIntire WS, Scrutton NS. Covalent attachment of "
                  "flavin adenine dinucleotide (FAD) and flavin mononucleotide "
                  "(FMN) to enzymes: the current state of affairs. Protein Sci "
                  "1998;7:7-20. doi:10.1002/pro.5560070102",
    # bilins (2026-11-27). All six verified against PubMed; the DOIs of the two
    # 1980s JBC papers, which PubMed does not carry, were read from Crossref.
    "schoenleber1984": "Schoenleber RW, Lundell DJ, Glazer AN, Rapoport H. "
                       "Bilin attachment sites in the alpha and beta subunits "
                       "of B-phycoerythrin. Structural studies on a doubly "
                       "peptide-linked phycoerythrobilin. J Biol Chem "
                       "1984;259:5481-5484. doi:10.1016/S0021-9258(18)91036-7",
    "nagy1985": "Nagy JO, Bishop JE, Klotz AV, Glazer AN, Rapoport H. Bilin "
                "attachment sites in the alpha, beta, and gamma subunits of "
                "R-phycoerythrin. Structural studies on singly and doubly "
                "linked phycourobilins. J Biol Chem 1985;260:4864-4868. "
                "doi:10.1016/S0021-9258(18)89151-7",
    "corbella2018": "Corbella M, Toa ZSD, Scholes GD, Luque FJ, Curutchet C. "
                    "Determination of the protonation preferences of bilin "
                    "pigments in cryptophyte antenna complexes. Phys Chem Chem "
                    "Phys 2018;20:21404-21416. doi:10.1039/c8cp02541j",
    "rockwell2015": "Rockwell NC, Martin SS, Lim S, Lagarias JC, Ames JB. "
                    "Characterization of red/green cyanobacteriochrome "
                    "NpR6012g4 by solution nuclear magnetic resonance "
                    "spectroscopy: a protonated bilin ring system in both "
                    "photostates. Biochemistry 2015;54:2581-2600. "
                    "doi:10.1021/bi501548t",
    "ulijasz2009": "Ulijasz AT, Cornilescu G, von Stetten D, Cornilescu C, "
                   "Velazquez Escobar F, Zhang J, Stankey RJ, Rivera M, "
                   "Hildebrandt P, Vierstra RD. Cyanochromes are blue/green "
                   "light photoreversible photoreceptors defined by a stable "
                   "double cysteine linkage to a phycoviolobilin-type "
                   "chromophore. J Biol Chem 2009;284:29757-29772. "
                   "doi:10.1074/jbc.M109.038513",
    "burgie2013": "Burgie ES, Walker JM, Phillips GN Jr, Vierstra RD. A "
                  "photo-labile thioether linkage to phycoviolobilin provides "
                  "the foundation for the blue/green photocycles in "
                  "DXCF-cyanobacteriochromes. Structure 2013;21:88-97. "
                  "doi:10.1016/j.str.2012.11.001",
}

#: flavins whose 8alpha methyl or C6 may be bound to the protein
FLAVINS = ("FAD", "FDA", "FAS", "FSH", "FMN", "FNR", "RFL")

#: bilins bound to the chain through a thioether on the exocyclic C3' (ring A,
#: atom `CAA`) and, when doubly linked, on the C18' (ring D, atom `CAD`).
#: Only the codes VERIFIED against a real `_struct_conn` are here (1XG0, 0.97 A:
#: CYS-SG to PEB CAA/CAD and to DBV CAA).
#:
#: The other bilin codes of the CCD are out, for two different reasons, both
#: measured on the components downloaded from the RCSB (2026-11-27, corrected
#: after the scientific review of F437):
#:   * CYC (phycocyanobilin) and BLA (biliverdin IX alpha) call the PROPIONATE
#:     methylenes CAA/CAD (CAA-CBA-CGA, carboxyl CGA/CGD). The same entry would
#:     put the thioether on a propionate.
#:   * M1V (mesobiliverdin) uses the SAME naming as PEB/PUB/DBV (propionates on
#:     CAB/CAC, carboxyls CGB/CGC). It is out only because no structure was
#:     checked, not because its names clash.
#: Careful with BLA: its exocyclic side chains are the VINYLS CAB=CBB and
#: CAC=CBC, so a biliverdin bound to a Cys is exactly the case `saturate`
#: exists for. `check_addition` aborts on it instead of letting it through.
BILINS = ("PEB", "PUB", "DBV")

CATALOGUE: tuple[Linkage, ...] = (
    Linkage("8alpha-histidyl-flavin", FLAVINS, "C8M", ("HIS", "HID", "HIE",
                                                      "HIP"),
          ("NE2", "ND1"), "FHI",
          ("vanillyl alcohol oxidase", "MAO-B", "cholesterol oxidase",
           "fructose dehydrogenase", "6-hydroxy-D-nicotine oxidase"),
          note="The link is through the 8alpha methyl of the isoalloxazine "
               "ring: on forming, that CH3 becomes CH2 and the imidazole is "
               "left N-substituted and NEUTRAL. If the link is through the ND1 "
               "the tautomer has to be shifted, or the ring comes out as an "
               "imidazolium and the adduct loses a negative charge (molechestra "
               "does it on its own).",
          citation="mewies1998"),
    Linkage("8alpha-cysteinyl-flavin", FLAVINS, "C8M", ("CYS", "CYM"), ("SG",),
          "FCY", ("mammalian monoamine oxidase A and B",),
          note="CAREFUL: in fungal MAO-N (3ZDN) the FAD is NOT covalent even "
               "though it is in the mammalian MAOs.",
          citation="mewies1998"),
    Linkage("6-S-cysteinyl-flavin", FLAVINS, "C6", ("CYS", "CYM"), ("SG",),
          "FC6", ("trimethylamine dehydrogenase",), citation="mewies1998"),
    Linkage("8alpha-tyrosyl-flavin", FLAVINS, "C8M", ("TYR",), ("OH",), "FTY",
          ("p-cresol methylhydroxylase",), citation="mewies1998"),
    Linkage("8alpha-aspartyl-flavin", FLAVINS, "C8M", ("ASP", "ASH"),
          ("OD1", "OD2"), "FAS", (("succinate dehydrogenase of some "
                                  "bacteria"),), citation="mewies1998"),
    Linkage("lipoyl-lysine", ("LPA", "LA2"), "C1", ("LYS", "LYN"), ("NZ",),
          "LLY", ("pyruvate / 2-oxoglutarate dehydrogenase complexes",
                  "glycine cleavage system"),
          note="The lipoyl arm moves between active sites; the bond is an "
               "amide with the NZ, which loses two H and is left neutral.",
          citation=None),
    Linkage("biotinyl-lysine", ("BTN",), "C11", ("LYS", "LYN"), ("NZ",), "BLY",
          ("pyruvate carboxylase", "acetyl-CoA carboxylase"),
          citation=None),
    Linkage("phosphopantetheine-serine", ("PNS", "PNY"), "P", ("SER",), ("OG",),
          "SPN", ("acyl carrier proteins (ACP)",
                  "polyketide synthases", "NRPS")),
    Linkage("bilin ring A cysteinyl", BILINS, "CAA", ("CYS", "CYM"), ("SG",),
          "BCY", ("phycoerythrin", "phycocyanin", "cryptophyte antenna "
                  "complexes (PE545, PC577, PC630, PC645)",
                  "cyanobacterial phycobilisomes"),
          note="The canonical attachment of a bilin, and the only one a singly "
               "linked one has: the thiol ADDS ACROSS the C3'=C3'' bond of "
               "ring A, so that carbon is left sp3 with the S and a methyl. In "
               "PEB and PUB the CCD already describes it saturated; in DBV it "
               "brings it DOUBLE, and without the addition rule the side chain "
               "comes out as a vinyl sulfide with two H fewer and nothing "
               "fails, because the formal charge does not change (molechestra "
               "F433).",
          citation="schoenleber1984", saturates=("CBA",),
          bicovalent_resname="BBC"),
    Linkage("bilin ring D cysteinyl", BILINS, "CAD", ("CYS", "CYM"), ("SG",),
          "BCD", ("B-phycoerythrin", "R-phycoerythrin",
                  "cryptophyte antenna complexes (PE545, PC577)"),
          note="The SECOND thioether of a doubly linked bilin, on the C18' of "
               "ring D. It adds across the C18'=C18'' bond, which the CCD of "
               "PEB and DBV brings double because it describes the FREE "
               "chromophore (F433). Its Cys is the one left as a separate unit: "
               "both bonds are Cys-SG and without a rule the order of the "
               "_struct_conn would decide, which with RESP is worth up to 0.8 "
               "e near the bond that is cut (F125).",
          citation="schoenleber1984", support=("nagy1985",),
          saturates=("CBD",), prefer_apart=True, bicovalent_resname="BBC"),
)

#: known BIcovalent adducts: the same cofactor bound to TWO residues.
#: The cofactor is merged with the FIRST residue and the second one stays as
#: another unit of the chain joined with `bond` (F78, see modres_param). This
#: is the FLAVIN name, which is what the F in FBC means; each family declares
#: its own in `Linkage.bicovalent_resname`.
BICOVALENT_RESNAME = "FBC"


# --------------------------------------------------------------------------- #
# Protonation state of the COFACTOR of an adduct                               #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CofactorState:
    """A named protonation state of the cofactor of a covalent adduct.

    The `_chem_comp_bond` of the CCD describes ONE species, and it is not always
    the one in the protein: for a bilin it is the NEUTRAL free base, with three
    N-H and one pyrroleninic N without H, exactly one proton short of the
    cationic species the literature supports. `changes`
    ((atom, nH, formal charge), ...) is applied on top of the valence rules and
    `charge` is the net charge the FUSED unit has to come out with; if it does
    not, the construction aborts, which is how a CCD that carries another
    chemistry is found out. Same shape as `modres.Variant`, which is what
    `modres_param.build` consumes.
    """
    name: str
    changes: tuple = ()
    charge: int | None = None
    description: str = ""
    citation: str | None = None
    support: tuple[str, ...] = ()


def _bilin_states(pyrroleninic: str) -> tuple[CofactorState, ...]:
    """The two states of a bilin, given the N its CCD leaves without an H.

    WHY THE DEFAULT IS THE PROTONATED ONE, and why it is a default and not an
    abort. Corbella et al. (2018) computed the pKa of the bilins of the
    cryptophyte antennae and validated them against absorption spectra measured
    from pH 4.0 to 9.4. Their own figures, from the abstract: **pKa > 8** for
    the pigments that interact with a Glu or an Asp side chain, which is where
    the doubly linked ones are, and **pKa > 7** for the DBV and MBV of the
    alpha chains, which have no anionic partner. Their conclusion: "the results
    support a preferential population of the fully protonated state for bilins
    in cryptophyte complexes under physiological conditions regardless of the
    specific type of pigment and local protein environment".

    Two honest caveats that the console notice and `methods` carry:
      * the pH range they analyse is that of the lumen, "pH ~5-7", not the 7.4
        molechestra protonates the protein at, and their two methods (PROPKA and
        APBS) differ by about two units, so the absolute numbers are soft;
      * for a bilin with NO anionic partner the same authors say "some minor
        fraction of these pigments could be present in their deprotonated
        form". The default is the same one, because it is still the majority
        species, but it is less firm there than for a doubly linked one.

    "Fully protonated" means the FOUR pyrrole N with an H and a cationic
    tetrapyrrole core: Rockwell et al. (2015) assign four N-H resonances by NMR
    and call it "a protonated, cationic bilin pi system". Ulijasz et al. (2009)
    report "fully protonated" for a bilin held by TWO thioethers, which is the
    closest direct measurement there is, but it is secondary support and not the
    same architecture: Burgie et al. (2013) showed that its second linkage is on
    the C10 of the methine bridge and is photolabile, not a C18' of ring D.

    That is the difference with `--heme-state` and `--fes-state`, which abort
    without a flag: there the crystal does not show the oxidation state of the
    metal AND there is no default in the literature. Here there is one, so
    molechestra uses it, says so on the console with its source and writes it into
    `methods`. `--bilin-state` changes it.

    The charge of the fused unit: tetrapyrrole core +1, two propionates -1 each
    (the valence rules already deprotonate them), thioethers and both backbones
    0 -> **-1**. The neutral free base of the CCD gives -2.
    """
    return (
        CofactorState(
            "protonated", ((pyrroleninic, 1, 1),), -1,
            "fully protonated (cationic) chromophore: the four pyrrole "
            "nitrogens with an H, tetrapyrrole core +1, two ionised "
            "propionates; net charge of the adduct -1. It is the majority "
            "species, with pKa > 8 when the chromophore pairs with a Glu or an "
            "Asp -- which is the case of the doubly linked ones -- and > 7 "
            "when it does not, where a small deprotonated fraction cannot be "
            "ruled out. Those pKa were analysed over the pH range of the "
            "lumen, ~5-7, and not over the 7.4 molechestra protonates the protein "
            "at",
            citation="corbella2018",
            support=("rockwell2015", "ulijasz2009", "burgie2013")),
        CofactorState(
            "neutral", (), -2,
            f"neutral free base, the species the CCD itself describes: "
            f"deprotonated at {pyrroleninic}, three N-H, net charge of the "
            f"adduct -2. It is the tautomer of the dictionary and molechestra does "
            f"not move it: for a doubly linked DBV it is the one Corbella et "
            f"al. indicate ('deprotonation should only occur in pyrrole unit "
            f"C'), and for a PEB the two inner rings are within 0.5 pKa units "
            f"of each other, with ring C slightly the more acidic of the two, "
            f"so the dictionary's tautomer is the less favoured one by that "
            f"margin",
            citation="corbella2018"),
    )


#: protonation states per CCD code of the COFACTOR. The first one is the
#: DEFAULT. Which nitrogen each dictionary leaves without an H was measured on
#: the components downloaded from the RCSB (2026-11-27): PEB -> NB, PUB -> NC,
#: DBV -> NC; the other three N carry one H each and the component is neutral.
COFACTOR_STATES: dict[str, tuple[CofactorState, ...]] = {
    "PEB": _bilin_states("NB"),
    "PUB": _bilin_states("NC"),
    "DBV": _bilin_states("NC"),
}

#: the flag that picks the state, per family, for the messages
STATE_FLAG = {"PEB": "--bilin-state", "PUB": "--bilin-state",
              "DBV": "--bilin-state"}


def cofactor_states(cof: str) -> tuple[CofactorState, ...]:
    """The protonation states molechestra knows for that cofactor ((), if none)."""
    return COFACTOR_STATES.get(cof.strip().upper(), ())


def cofactor_state(cof: str, name: str | None) -> CofactorState | None:
    """The named state, or None if the cofactor has none or the name is not
    one of them."""
    states = cofactor_states(cof)
    if not states:
        return None
    if name is None:
        return states[0]
    return next((s for s in states if s.name == name), None)


def choose_state(cof: str, requested: str | None) -> CofactorState | None:
    """The state of the cofactor of an adduct, from the flag or the default.

    Without a request the default is used and the console SAYS SO with its
    source: the species is not in the crystal and the reader of the methods has
    to know which one was modelled."""
    states = cofactor_states(cof)
    flag = STATE_FLAG.get(cof.strip().upper(), "--bilin-state")
    if not states:
        if requested:
            known = ", ".join(sorted(COFACTOR_STATES))
            raise PreflightError(
                f"{flag} {requested}: {cof.upper()} has no protonation states "
                f"in molechestra. The flag is for the bilins ({known}); the state "
                "of any other cofactor comes from its CCD.")
        return None
    if requested is None:
        s = states[0]
        LOG.warning(
            "covalent: the protonation state of %s is NOT in the crystal. "
            "molechestra uses the default, '%s' (%s), from %s. Change it with %s "
            "{%s}; 'methods' writes down which one was used.",
            cof.upper(), s.name, s.description, CITATIONS.get(s.citation, "?"),
            flag, ",".join(x.name for x in states))
        return s
    s = cofactor_state(cof, requested)
    if s is None:
        raise PreflightError(
            f"{flag} '{requested}' is not a state of {cof.upper()}. "
            f"Available: {', '.join(x.name for x in states)}.")
    return s


#: The SECOND residue of a bicovalent adduct (the one left as a separate unit),
#: by (resname, atom that makes the bond): the ff14SB parent of its backbone and
#: the integer charge the construction has to come out with. The parent is the
#: ff14SB unit whose side chain has the same chemistry once the bond replaces
#: the H: a Cys bound through the SG is a thioether (CYX, F78); a His bound
#: through the ND1 is left with the NE2 of pyridine type (like HID, with the
#: substituent where HID has the H).
#: Only what is VERIFIED on a real structure goes in here (F78: 3D2H with the
#: Cys apart; F125: 3D2H with the His apart through the ND1). A residue that is
#: not here aborts in `separate` with instructions: a His bound through the NE2
#: has no real structure behind it (F125 review), and Tyr, Ser, Thr, Asp, Glu or
#: Lys as a second residue do not appear in any metal-free cofactor of the PDB.
SECOND: dict[tuple[str, str], tuple[str, int]] = {
    ("CYS", "SG"): ("CYX", 0), ("CYM", "SG"): ("CYX", 0),
    ("HIS", "ND1"): ("HID", 0), ("HID", "ND1"): ("HID", 0),
    ("HIE", "ND1"): ("HID", 0),
}

#: compatibility: the Cys resnames, which are the preferred second residue when
#: nobody says otherwise (the case verified first)
SECOND_SUPPORTED = ("CYS", "CYM")


def second_parent(resname: str, atom: str) -> tuple[str, int] | None:
    """(ff14SB parent, integer charge) of the second residue, or None if that
    combination is not supported."""
    return SECOND.get((resname.strip().upper(), atom.strip().upper()))


def by_name(name: str | None) -> Linkage | None:
    """The catalogue entry with that `name` (what a residue of an adduct carries
    in its 'union' key)."""
    if not name:
        return None
    return next((u for u in CATALOGUE if u.name == name), None)


def _second_priority(r: dict) -> int:
    """How suitable `r` is as the residue left apart: the one its linkage
    DECLARES (a bilin: the Cys of ring D), then the Cys (the usual case, 3D2H),
    then any other supported one.

    The declaration is needed because `SECOND` looks at (resname, atom) and in a
    doubly linked bilin BOTH bonds are Cys-SG: without it the two tied, `sorted`
    is stable and the order of the `_struct_conn` decided which residue was
    merged. F125 measured that with RESP the partition is not innocuous (up to
    0.8 e on the atoms next to the bond that is cut), so it cannot depend on the
    order of a file."""
    if not second_parent(r["resname"], r["atom_res"]):
        return 0
    u = by_name(r.get("union"))
    declared = 2 if (u is not None and u.prefer_apart) else 0
    return declared + (2 if r["resname"].upper() in SECOND_SUPPORTED else 1)


def order_bicovalent(adduct: "Adduct", merge: tuple | None = None
                        ) -> "Adduct":
    """Decides which residue is merged with the cofactor (the first one) and
    which is left as a separate unit (the second one).

    Without `merge` the order of the `_struct_conn` decides nothing: the Cys
    is left apart if there is one (F78 review) and if not, the residue supported
    by SECOND. With `merge` = (chain, number) (--covalent-fuse) that residue
    is the one that is merged."""
    if not adduct.bicovalent:
        return adduct
    if merge is not None:
        r = sorted(adduct.residues,
                   key=lambda x: (x["chain"], x["resseq"]) != merge)
    else:
        r = sorted(adduct.residues, key=_second_priority)
    return Adduct(adduct.cof_resname, adduct.cof_chain, adduct.cof_num, r,
                  adduct.resname, adduct.state)


def choose_fusion(adduct: "Adduct", spec: str | None) -> "Adduct":
    """--covalent-fuse CHAIN:NUM: the residue of a bicovalent adduct that is
    merged with the cofactor; the other is left as a separate unit joined with
    `bond`."""
    if not spec:
        return adduct
    tok = str(spec).strip()
    try:
        ch, num = tok.split(":")
        requested = (ch.strip(), int(num))
    except ValueError:
        raise PreflightError(
            f"--covalent-fuse is malformed: '{tok}'. Format 'CHAIN:NUMBER' "
            "(the residue that is merged with the cofactor).")
    if not adduct.bicovalent:
        LOG.warning("covalent: --covalent-fuse %s does nothing: %s is bound to "
                    "a single residue.", tok, adduct.label)
        return adduct
    if requested not in {(r["chain"], r["resseq"]) for r in adduct.residues}:
        available = ", ".join(f"{r['chain']}:{r['resseq']}"
                                for r in adduct.residues)
        raise PreflightError(
            f"--covalent-fuse {tok} is not one of the residues bound to "
            f"{adduct.cof_resname}{adduct.cof_num}. Available: "
            f"{available}.")
    out = order_bicovalent(adduct, merge=requested)
    if not default_partition(out):
        d = order_bicovalent(adduct).residues[0]
        LOG.warning(
            "covalent: --covalent-fuse %s changes the partition of %s with "
            "respect to the default one (merging %s%d). The charges near the "
            "bond that is cut DEPEND on the partition: in 3D2H, with RESP, up "
            "to 0.8 e on the C8M and H with +0.4/+0.55 that are an artefact of "
            "the integer charge restraint (F125). The verified partition is "
            "the default one; use this one only with a reason and declare it "
            "('methods' writes it down).", tok, adduct.label, d["resname"],
            d["resseq"])
    return out


def default_partition(adduct: "Adduct") -> bool:
    """True if the merged residue is the one molechestra picks without
    --covalent-fuse (or if the adduct is not bicovalent)."""
    if not adduct.bicovalent:
        return True
    d = order_bicovalent(adduct).residues[0]
    r = adduct.residues[0]
    return (d["chain"], d["resseq"]) == (r["chain"], r["resseq"])


def second_unit(resname: str) -> str:
    """Resname of the unit of the SECOND residue of a bicovalent adduct: the
    first two letters + F (CYS/CYM -> CYF, HIS/HIE -> HIF). It does not clash
    with any ff14SB residue: none of them ends in F."""
    return f"{resname.strip().upper()[:2]}F"


def lookup(cof: str, cof_atom_name: str, res: str, res_atom_name: str) -> Linkage | None:
    cof, res = cof.upper(), res.upper()
    for u in CATALOGUE:
        if (cof in u.cofactor and cof_atom_name.upper() == u.cof_atom
                and res in u.residue and res_atom_name.upper() in u.res_atom):
            return u
    return None


def added_across(cof: str, cof_atom: str, res: str, res_atom: str
                     ) -> tuple[str, ...]:
    """Neighbours of `cof_atom` whose double bond this linkage SATURATES.

    () when the combination is not in the catalogue: a rule that is not
    declared is not applied."""
    u = lookup(cof, cof_atom, res, res_atom)
    return u.saturates if u else ()


def bicovalent_resname(cof: str, cof_atom: str, res: str,
                           res_atom: str) -> str:
    """Resname of the BIcovalent adduct of that family.

    `FBC` means 'bicovalent FLAVIN' and is the default because it is the family
    the name was coined for and the one the parameter library already has
    entries under; a bilin is `BBC`."""
    u = lookup(cof, cof_atom, res, res_atom)
    return u.bicovalent_resname if u else BICOVALENT_RESNAME


# --------------------------------------------------------------------------- #
# Detection                                                                    #
# --------------------------------------------------------------------------- #
@dataclass
class Adduct:
    """A cofactor bound to one or two residues of the chain."""
    cof_resname: str
    cof_chain: str
    cof_num: int
    residues: list          #: [{"chain","resseq","resname","atom_res","atom_cof","union"}]
    resname: str            #: resname of the adduct (tleap unit)
    state: str | None = None  #: protonation state of the cofactor (CofactorState.name)

    @property
    def label(self) -> str:
        r = " + ".join(f"{x['resname']}{x['resseq']}@{x['atom_res']}"
                       for x in self.residues)
        return f"{self.cof_resname}{self.cof_num}({self.cof_chain}) - {r}"

    @property
    def bicovalent(self) -> bool:
        return len(self.residues) > 1


def detect(cif, cof_resname: str | None, protein_atoms: list,
             allowed_chains: set | None = None) -> list[Adduct]:
    """Covalent adducts between the cofactor and the chain, from `_struct_conn`.

    ONLY the `_struct_conn` of the mmCIF is used and not the geometry: a short
    contact is not a bond, and confusing them would create an invented covalent
    bond.
    """
    from . import modres

    if not cof_resname:
        return []
    cof = cof_resname.upper()
    bond_list = modres.covalent_bonds(cif)
    if not bond_list:
        return []

    # the real resname of each protein residue, in case it has already been
    # through protonate
    resnames = {(a.chain, a.resseq): a.resname for a in protein_atoms}

    by_cofactor: dict = {}
    for e in bond_list:
        # the cofactor may be on either of the two sides
        if e["res1"].upper() == cof and e["res2"].upper() != cof:
            c = (e["chain1"], e["num1"], e["atom1"])
            r = (e["chain2"], e["num2"], e["res2"], e["atom2"])
        elif e["res2"].upper() == cof and e["res1"].upper() != cof:
            c = (e["chain2"], e["num2"], e["atom2"])
            r = (e["chain1"], e["num1"], e["res1"], e["atom1"])
        else:
            continue
        if allowed_chains and c[0] not in allowed_chains:
            continue
        if (r[0], r[1]) not in resnames:
            LOG.debug("covalent: the bond to %s%d is not to a protein residue; "
                      "it is ignored", r[2], r[1])
            continue
        by_cofactor.setdefault((c[0], c[1]), []).append((c[2], r))

    adducts = []
    for (ch, num), linkages in sorted(by_cofactor.items()):
        bound_residues, junction_names = [], []
        for atom_cof, (rch, rnum, rres, ratom) in linkages:
            actual = resnames.get((rch, rnum), rres)
            u = lookup(cof, atom_cof, actual, ratom)
            if u is None:
                LOG.warning(
                    "covalent: %s%d@%s is covalently bound to %s%d@%s and that "
                    "combination is not in the molechestra catalogue. It is handled "
                    "all the same (the chemistry comes from the mmCIF "
                    "dictionary), but check the result.", cof, num, atom_cof,
                    actual, rnum, ratom)
            bound_residues.append({"chain": rch, "resseq": rnum, "resname": actual,
                             "atom_res": ratom, "atom_cof": atom_cof,
                             "union": u.name if u else None})
            if u:
                junction_names.append(u)
        if len({(r["chain"], r["resseq"]) for r in bound_residues}) != len(bound_residues):
            # the same residue appears twice (duplicated altloc in the CIF)
            seen, unique = set(), []
            for r in bound_residues:
                k = (r["chain"], r["resseq"], r["atom_res"])
                if k not in seen:
                    seen.add(k)
                    unique.append(r)
            bound_residues = unique
        if len(bound_residues) > 1:
            # the name says the FAMILY: FBC is a bicovalent flavin and a bilin
            # is not one (the resname ends up in the output files)
            resname = (junction_names[0].bicovalent_resname if junction_names
                       else BICOVALENT_RESNAME)
        else:
            resname = (junction_names[0].resname if junction_names else "CVX")
        adducts.append(order_bicovalent(
            Adduct(cof, ch, num, bound_residues, resname)))
    return adducts


def choose_linkage(adduct: Adduct, spec: str | None) -> Adduct:
    """--covalent-link RES:NUM: keep ONE of the bonds of a bicovalent adduct.
    Returns the trimmed adduct."""
    if not spec:
        return adduct
    requested = None
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            ch, num = tok.split(":")
            requested = (ch.strip(), int(num))
        except ValueError:
            raise PreflightError(
                f"--covalent-link is malformed: '{tok}'. Format "
                "'CHAIN:NUMBER' (the residue whose bond IS modelled).")
    if requested is None:
        return adduct
    chosen = [r for r in adduct.residues
                if (r["chain"], r["resseq"]) == requested]
    if not chosen:
        available = ", ".join(f"{r['chain']}:{r['resseq']}"
                                for r in adduct.residues)
        raise PreflightError(
            f"--covalent-link {requested[0]}:{requested[1]} is not one of the "
            f"residues bound to {adduct.cof_resname}{adduct.cof_num}. "
            f"Available: {available}.")
    discarded = [r for r in adduct.residues if r not in chosen]
    # F78: modelling only one left the other at bonding distance and WITHOUT a
    # bond (3D2H: Cys166@SG at 1.76 A from FAD@C6, the thiol H at 0.63 A). It is
    # not an approximation: it is an impossible system. molechestra already models
    # both.
    raise PreflightError(
        f"--covalent-link {requested[0]}:{requested[1]}: {adduct.cof_resname}"
        f"{adduct.cof_num} is bicovalent and modelling a single bond leaves "
        "the other one (" + ", ".join(
            f"{r['resname']}{r['resseq']}@{r['atom_res']}-"
            f"{r['atom_cof']}" for r in discarded) +
        ") at bonding distance WITHOUT a bond: two overlapping atoms that "
        "'validate' stops. molechestra models both bonds: run without "
        "--covalent-link (or --no-covalent to treat it as a loose cofactor).")


def check(adduct: Adduct, args) -> None:
    """What makes an adduct impossible to treat as one single unit."""
    chains = {r["chain"] for r in adduct.residues}
    if len(chains) > 1:
        raise StageError(
            f"[covalent] the cofactor {adduct.label} is bound to residues "
            f"of different chains ({', '.join(sorted(chains))}).\n"
            "  An adduct like that cannot be described as a residue of one "
            "chain. Ways out: --chains to keep a single copy, or "
            "--no-covalent to treat it as a loose cofactor (it changes the "
            "chemistry: the cofactor can dissociate in the MD).")
    if len(adduct.residues) > 2:
        raise StageError(
            f"[covalent] the cofactor {adduct.label} is bound to "
            f"{len(adduct.residues)} residues. molechestra supports up to two "
            "(mono and bicovalent).")
    if adduct.bicovalent:
        nums = sorted(r["resseq"] for r in adduct.residues)
        LOG.info("covalent: %s is BICOVALENT: the cofactor is merged with "
                 "residue %d and %d is left as another unit of the chain "
                 "joined with 'bond'; the junction parameters come from a "
                 "molecule that contains both bonds (F78).", adduct.label,
                 adduct.residues[0]["resseq"], adduct.residues[1]["resseq"])
        if len(set(nums)) < 2:
            raise StageError(
                f"[covalent] {adduct.label}: the two bonds go to the SAME "
                "residue; that case is not supported. Way out: --no-covalent.")
        seg = adduct.residues[1]
        if second_parent(seg["resname"], seg["atom_res"]) is None:
            other = adduct.residues[0]
            supported = ", ".join(sorted({f"{r}@{a}" for r, a in SECOND}))
            alternative = (
                f" The other residue ({other['resname']}{other['resseq']}@"
                f"{other['atom_res']}) CAN be left apart: --covalent-fuse "
                f"{seg['chain']}:{seg['resseq']} merges the cofactor with "
                f"{seg['resname']}{seg['resseq']} and leaves "
                f"{other['resname']}{other['resseq']} apart."
                if second_parent(other["resname"], other["atom_res"]) else "")
            raise StageError(
                f"[covalent] {adduct.label} is bicovalent and the residue "
                f"that would be left as a separate unit, {seg['resname']}"
                f"{seg['resseq']}@{seg['atom_res']}, is not supported. To "
                "split the molecule into two units the ff14SB parent of that "
                "residue with the bond in place of the H is needed, and only "
                f"these are verified: {supported}." + alternative +
                " Otherwise, --no-covalent (it changes the chemistry: the "
                "cofactor is left loose). To add the combination: "
                "covalent.SECOND, with a verification on a real structure "
                "(PROJECT 5.16).")


#: neutral valence of the elements that can receive the covalent bond
VALENCE = {"N": 3, "O": 2, "S": 2, "C": 4}


def saturate(atoms: list, bonds: list, additions: list) -> list[dict]:
    """Lowers to SINGLE the double bond the covalent bond ADDS ACROSS (F433).

    THE PROBLEM, with the real case. In a doubly linked bilin the second
    thioether is formed on the `CAD` (the C18' of ring D), and that bond
    saturates the C18'=C18'' double bond: the real species is
    `C3D-CH(SG)-CH3`, sp3. The CCD does not know it, because it describes the
    FREE chromophore, and the `_chem_comp_bond` of PEB and DBV brings
    `CAD=CBD` DOUBLE. Measured on the components of the RCSB, with and without
    the bond on the CAD:

        PEB: CAD-CBD order 2 | free CAD nH=1 CBD nH=2 | with SG CAD nH=0 CBD nH=2
        DBV: CAD-CBD order 2 | free CAD nH=1 CBD nH=2 | with SG CAD nH=0 CBD nH=2
        PUB: CAD-CBD order 1 | free CAD nH=2 CBD nH=3 | with SG CAD nH=1 CBD nH=3

    What came out was a **vinyl sulfide** `C3D-C(SG)=CH2`: wrong hybridisation,
    wrong GAFF2 types and TWO HYDROGENS FEWER. And `shift_tautomer` does not
    catch it, because its guard is `bond_order_sum(name) <= valence -> continue`
    and the CAD is left at exactly 4, which is the valence of carbon: it goes
    out without touching anything and without logging.

    WHY THE RULE IS DECLARED AND NOT DEDUCED. "A covalent bond on a carbon with
    a double bond saturates it" is FALSE for the 6-S-cysteinyl-flavin molechestra
    already supports: there the S lands on an AROMATIC carbon and the
    attachment is a substitution that takes an H away, not an addition. The
    difference between addition and substitution is chemistry, not arithmetic,
    so it comes from `Linkage.saturates`, per entry.

    `additions` = ((atom that receives the bond, neighbour), ...). A bond the
    dictionary already carries single (PUB, and ring A of PEB) is left alone:
    those components are deposited in the saturated form.
    """
    out = [dict(b) for b in bonds]
    names = {a["name"] for a in atoms}
    for atom, neighbour in additions:
        if atom not in names or neighbour not in names:
            LOG.warning(
                "covalent: the catalogue says the bond on %s adds across the "
                "%s-%s bond and %s is not in the piece (a disordered or "
                "trimmed side chain). The rule is NOT applied: check the "
                "hybridisation and the hydrogens of %s before trusting the "
                "parameters.", atom, atom, neighbour,
                atom if atom not in names else neighbour, atom)
            continue
        b = next((x for x in out if {x["a1"], x["a2"]} == {atom, neighbour}),
                 None)
        if b is None:
            LOG.warning(
                "covalent: the catalogue says the bond on %s adds across the "
                "%s-%s bond, and the dictionary of this component does not "
                "have it. The side chain is left as the dictionary describes "
                "it: check the hybridisation and the hydrogens of %s.",
                atom, atom, neighbour, atom)
            continue
        if b["order"] == 1:
            LOG.debug("covalent: %s-%s already comes SINGLE in the dictionary; "
                      "there is nothing to saturate", atom, neighbour)
            continue
        b["order"] = 1
        LOG.info(
            "covalent: the bond on %s ADDS ACROSS the %s=%s double bond, which "
            "is left SINGLE: the real species is the saturated thioether and "
            "not a vinyl sulfide (two H fewer and sp2 instead of sp3). The "
            "formal charge does not change, so without this nothing would fail "
            "(molechestra F433).", atom, atom, neighbour)
    return out


def check_addition(cof: str, cof_atom: str, res: str, res_atom: str,
                       atoms: list, bonds: list) -> None:
    """Aborts on a covalent bond molechestra does not know, onto a carbon that
    carries an ISOLATED double bond (F437).

    `detect` lets an uncatalogued combination through on purpose: the chemistry
    comes from the mmCIF dictionary and warning is better than refusing a
    cofactor nobody surveyed. That is safe when the bond REPLACES a hydrogen,
    which is what happens on an aromatic carbon or a heteroatom. It is NOT safe
    on a carbon with an isolated C=C, because there the bond is an ADDITION and
    the side chain has to be saturated: without the rule the species comes out
    sp2, with two hydrogens fewer, and the formal charge does not change, so
    nothing else would fail (F433).

    The real case this catches is biliverdin (BLA), whose exocyclic side chains
    are the vinyls CAB=CBB and CAC=CBC and which is bound through a thioether in
    the bacteriophytochromes.

    Two kinds of double bond are deliberately NOT counted, because on both the
    attachment is a substitution and not an addition: an AROMATIC one (the C6 of
    a flavin) and one to anything that is not a carbon (the C=O of an amide or a
    thioester, the C=N of a Schiff base). Without the second exclusion the guard
    would stop an uncatalogued acyl linkage that molechestra already handles right,
    and would explain it with hydrogens that do not exist.
    """
    if lookup(cof, cof_atom, res, res_atom) is not None:
        return                                 # declared: `saturate` handles it
    name = cof_atom.strip()
    elements = {a["name"]: (a.get("element") or a["name"][:1]).strip().upper()
                for a in atoms}
    if elements.get(name) != "C":
        return
    # ONLY a C=C to another carbon. A C=O or a C=N is a carbonyl or an imine,
    # where the bond SUBSTITUTES (the amide of a lipoyl-Lys, an acyl-enzyme, a
    # Schiff base): aborting there would stop a linkage molechestra handles
    # correctly, and with a message about hydrogens that do not exist.
    partner = [b["a2"] if b["a1"] == name else b["a1"] for b in bonds
               if b["order"] == 2 and name in (b["a1"], b["a2"])
               and not b.get("aromatic")]
    partner = [p for p in partner if elements.get(p) == "C"]
    if not partner:
        return
    raise StageError(
        f"[covalent] {cof.upper()}@{name} is covalently bound to "
        f"{res.upper()}@{res_atom.strip()} and that combination is not in the "
        f"molechestra catalogue, and {name} carries a C=C to "
        f"{', '.join(partner)} that is not aromatic.\n"
        "  On a carbon like that the bond is an ADDITION: it saturates the "
        "double bond, and the side chain is left sp3 with two more hydrogens. "
        "molechestra does not deduce that (on an aromatic carbon the same bond "
        "SUBSTITUTES instead), so it would silently parameterise a species "
        "with the wrong hybridisation and two hydrogens missing, and the "
        "formal charge would not change, so nothing else would catch it "
        "(F433/F437).\n"
        "  Ways out: add the linkage to covalent.CATALOGUE with its "
        "`saturates`, verified on a real structure (PROJECT 5.16), or "
        "--no-covalent to treat the cofactor as loose (it changes the "
        "chemistry).")


def shift_tautomer(atoms: list, bonds: list, substituted: list) -> list:
    """Moves the double bond when the covalent bond leaves an atom
    hypervalent.

    THE PROBLEM, with a real case. The `_chem_comp_bond` of HIS describes ONE
    fixed tautomer: `ND1=CE1` double and the H on NE2. If the cofactor binds to
    the ND1 (which is what happens in 3D2H), that nitrogen is left with 4 bonds
    and the valence rules read it as an **imidazolium (+1)**: the adduct came
    out with charge -1 instead of -2, without anything failing.

    The real chemistry is that on substituting an N of the imidazole the
    tautomer shifts: the double bond moves to the other side and the H of the
    other nitrogen leaves. The result is a NEUTRAL N-substituted imidazole.

    This holds for any N=C-N amidine motif (histidine, adenine, the guanidine of
    an Arg), which is where the case shows up.
    """
    elem = {a["name"]: (a["element"] or a["name"][:1]).strip().upper()
            for a in atoms}
    out = [dict(b) for b in bonds]

    def bond_order_sum(name):
        return sum(b["order"] for b in out
                   if name in (b["a1"], b["a2"]))

    for name in substituted:
        el = elem.get(name)
        val = VALENCE.get(el)
        if val is None or bond_order_sum(name) <= val:
            continue
        # the double bond left over, and the bridging atom that holds it
        double = next((b for b in out if b["order"] == 2
                      and name in (b["a1"], b["a2"])), None)
        if double is None:
            LOG.warning(
                "covalent: %s is left with valence %d on forming the covalent "
                "bond and there is no double bond to move. The formal charge "
                "of the adduct may be wrong: check it.",
                name, bond_order_sum(name))
            continue
        bridge = double["a2"] if double["a1"] == name else double["a1"]
        # the neighbour of the bridge that can TAKE the double bond
        candidates = []
        for b in out:
            if b["order"] != 1 or bridge not in (b["a1"], b["a2"]):
                continue
            other = b["a2"] if b["a1"] == bridge else b["a1"]
            if other == name or elem.get(other) != el:
                continue
            if bond_order_sum(other) < VALENCE.get(elem[other], 0):
                candidates.append(b)
        if not candidates:
            LOG.warning(
                "covalent: I could not rearrange the tautomer on binding %s: "
                "the adduct is left with a formal charge that has to be "
                "checked by hand.", name)
            continue
        double["order"] = 1
        candidates[0]["order"] = 2
        other = (candidates[0]["a2"] if candidates[0]["a1"] == bridge
                else candidates[0]["a1"])
        LOG.info("covalent: on binding %s the tautomer was shifted: the double "
                 "bond %s=%s moves to %s=%s (that way the N-substituted ring "
                 "is left NEUTRAL, which is the real species).", name,
                 name, bridge, bridge, other)
    return out


def summary(adducts: list) -> str:
    return "; ".join(f"{a.label} -> {a.resname}" for a in adducts)


def list_all() -> list[dict]:
    """The catalogue, for 'molechestra params --covalent'."""
    return [{"nombre": u.name, "cofactor": list(u.cofactor),
             "atomo_cof": u.cof_atom, "residuo": list(u.residue),
             "atomo_res": list(u.res_atom), "resname": u.resname,
             "familias": list(u.families), "nota": u.note,
             "satura": list(u.saturates), "aparte": u.prefer_apart,
             "resname_bicovalente": u.bicovalent_resname,
             # the names of the states are the same for every code of the
             # entry; only the nitrogen each dictionary leaves without an H
             # changes
             "estados": [{"nombre": s.name, "carga": s.charge,
                          "descripcion": s.description,
                          "cita": CITATIONS.get(s.citation)
                          if s.citation else None}
                         for s in cofactor_states(u.cofactor[0])],
             "cita": CITATIONS.get(u.citation) if u.citation else None,
             "apoyo": [CITATIONS[k] for k in u.support if k in CITATIONS]}
            for u in CATALOGUE]
