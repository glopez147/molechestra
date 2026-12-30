"""BONDED metal sites with the parameter packages that ship (F5, 2026-09-30).

The non-bonded model (`--keep-ions`, Li/Merz 12-6) leaves the metal as a loose
particle. An Fe-S cluster or a catalytic/structural Zn need the BONDED model:
the metal covalently joined to the residues that coordinate it, with charges and
constants derived for THAT site. It is built just like in the AMBER tutorials:
the coordinating residues are renamed to the package unit (CYS -> CYA,
HIS -> HD1...), their .prep/.frcmod are loaded and the metal-ligand bond is
DECLARED in tleap (the F56 mechanism, `bonds.py`).

Only packages that were free and downloadable without registration when they
were taken (project rule): three come from outside and four were derived here with MCPB.py + Psi4 (F260, F900), because what
Carvalho & Swart publish for those two clusters is not a complete set. Calling
all seven "published" hands OUR RESP charges to the literature; and of the
three, only fe4s4-swart and zaff have a parameters paper of their own (F900).
They are in cofactors/published/metal/ with their originals and every change
documented in their README:

  * fe4s4-swart : [Fe4S4(SCys)4]2- (Carvalho & Swart 2014, compiled by
                  Szaleniec in the AMBER Parameter Database). FIXED: the 4
                  Cys had the carbonyl C and O charges swapped.
  * zaff        : four-coordinate Zn (Peters, Merz et al. 2010). FIXED: its
                  N2/N3/NT/NY/O2 types exist in ff14SB and its NONB overwrote
                  the LJ of EVERY carboxylate in the protein; they were renamed.
  * hemo-cys-4zf6 : five-coordinate heme b with an axial Cys, Fe(III) high
                  spin (the P450 4ZF6 model of the MCPB.py tutorial).
  * fe2s2-{ox,red}-mcpb, fe3s4-{ox,red}-mcpb : NOT published, DERIVED here with
                  MCPB.py + Psi4 (F260), because what Carvalho & Swart publish
                  for these two clusters is not a complete set. Registered by
                  `_register_fes_packages` when their site.json exists.

Stages: 'separate' detects and decides (metal_sites.json), 'protonate' renames
the coordinating residues and records the bonds, 'assemble' puts the metal into
the complex and 'tleap' loads the parameters.
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import reskey
from .errors import StageError
from .resnames import CRYSTAL_WATER_NAMES

LOG = logging.getLogger("molechestra")

METAL_DIR = Path(__file__).resolve().parent / "cofactors" / "published" / "metal"

#: chain and first resseq the metals enter the complex with: they must not
#: clash with the protein (protein resseqs rarely go beyond 5000)
METAL_CHAIN = "M"
METAL_RESSEQ = 9001

#: maximum Zn-donor distance (A) to count it in the first shell, by element:
#: Zn-N 2.0-2.2 / Zn-O 1.9-2.3 / Zn-S 2.3-2.4. With a single 2.7 cutoff the
#: carbonic anhydrase 3KS3 came out five-coordinate because of a water at
#: 2.57 A (a weak second-shell contact; the real ligands sit at 1.90-2.04).
CUTOFF_ZN = {"N": 2.4, "O": 2.4, "S": 2.7}
#: up to here a donor left out is WARNED about (so that the decision shows,
#: not so that it counts)
ZN_WARNING = 2.8
CUTOFF_FE_SG = 2.6

# --------------------------------------------------------------------------- #
# Catalogue                                                                    #
# --------------------------------------------------------------------------- #
PACKAGES: dict[str, dict] = {
    "fe4s4-swart": {
        "dir": "fe4s4-swart",
        "prep": ["SF4.prepi", "CYA.in", "CYB.in", "CYC.in", "CYD.in"],
        "frcmod": ["FE4S4_Cys4.frcmod"],
        # addAtomTypes: type, element, hybridisation
        "tipos": [("FU", "Fe", "sp3"), ("FO", "Fe", "sp3"), ("FD", "Fe", "sp3"),
                  ("FP", "Fe", "sp3"), ("SU", "S", "sp3"), ("SD", "S", "sp3"),
                  ("SR", "S", "sp3")],
        "cita": ("A. T. P. Carvalho, M. Swart, J. Chem. Inf. Model. 54 (2014) "
                 "613-620, doi:10.1021/ci400718m; recopilado por M. Szaleniec, "
                 "AMBER Parameter Database (amber.manchester.ac.uk)"),
        "ff_origin": "parm99",
    },
    "zaff": {
        "dir": "zaff",
        "prep": ["ZAFF.prep"],
        "frcmod": ["ZAFF.frcmod"],
        "tipos": ([("ZN", "Zn", "sp3")]
                  + [(f"S{i}", "S", "sp3") for i in range(1, 6)]
                  + [(t, "N", "sp2") for t in ("N1", "N4", "N5", "N6", "N7",
                                               "N8", "N9", "N0", "NQ", "NP",
                                               "NR", "E1", "E2", "Z2", "Z3",
                                               "ZT", "ZY")]
                  + [(t, "O", "sp3") for t in ("O1", "O3", "O4", "ZO")]
                  + [("D1", "O", "sp2"), ("D2", "O", "sp2")]),
        "cita": ("M. B. Peters, Y. Yang, B. Wang, L. Fusti-Molnar, M. N. Weaver, "
                 "K. M. Merz Jr., J. Chem. Theory Comput. 6 (2010) 2935-2947, "
                 "doi:10.1021/ct1002626 (ZAFF, ambermd.org)"),
        "ff_origin": "ff99SB",
    },
    "hemo-cys-4zf6": {
        "dir": "hemo-cys-4zf6",
        "prep": [],
        # .mol2 units (the way MCPB.py leaves them): (name, file)
        "mol2": [("HM1", "HM1.mol2"), ("CM1", "CM1.mol2"), ("FE1", "FE1.mol2")],
        # amino acid .mol2 units: no head/tail in the mol2, they are set in
        # tleap (N head, C tail) so that loadpdb joins them to the chain
        "aminoacidos": ["CM1"],
        "frcmod": ["HEMO_4ZF6.frcmod"],
        # M1/Y1-Y5: those of the tutorial's 4ZF6_tleap.in; cG...oG: the GAFF
        # types of the heme, renamed (element and hybridisation from
        # leaprc.gaff), see tools/heme_metal/convert_4zf6.py
        "tipos": [("M1", "Fe", "sp3"), ("Y1", "S", "sp3"), ("Y2", "N", "sp3"),
                  ("Y3", "N", "sp3"), ("Y4", "N", "sp3"), ("Y5", "N", "sp3"),
                  ("cG", "C", "sp2"), ("cH", "C", "sp2"), ("cI", "C", "sp3"),
                  ("cJ", "C", "sp2"), ("cK", "C", "sp2"), ("cL", "C", "sp2"),
                  ("cM", "C", "sp2"), ("hG", "H", "sp3"), ("hH", "H", "sp3"),
                  ("oG", "O", "sp2")],
        "cita": ("P. Li, K. M. Merz Jr., J. Chem. Inf. Model. 56 (2016) "
                 "599-604, doi:10.1021/acs.jcim.5b00674 (MCPB.py); modelo del "
                 "hemo de P450 4ZF6 del tutorial de MCPB.py (ambermd.org)"),
        "ff_origin": "ff14SB",
        # the Fe LJ is the IOD of Li et al. (JPCB 2015) for Fe3+ in TIP3P
        # (comment in 4ZF6_mcpbpy.frcmod): with another water it does not apply
        "agua": "tip3p",
    },
}

#: Fe4S4: the type of each name in the SF4 unit, and which Fe each S has
#: OPPOSITE it (the cubane S is bound to the other three). Taken from the
#: connectivity of SF4.prepi (main chain + LOOP).
FE_TYPE = {"FE1": "FU", "FE2": "FO", "FE3": "FD", "FE4": "FP"}
S_TYPE = {"SK": "SU", "SL": "SU", "SM": "SD", "SN": "SD"}
S_OPPOSITE = {"FE1": "SN", "FE2": "SM", "FE3": "SK", "FE4": "SL"}
#: r0 (A) of each Fe-S type pair in FE4S4_Cys4.frcmod
R0_FES = {("FU", "SU"): 2.35, ("FD", "SD"): 2.35, ("FU", "SD"): 2.22,
          ("FD", "SU"): 2.22, ("FO", "SU"): 2.35, ("FP", "SD"): 2.35,
          ("FO", "SD"): 2.22, ("FP", "SU"): 2.22}
#: Cys that goes with each Fe ("The corresponding cysteines CyA-D connect with
#: Fe1-4, respectively")
FE_CYS = {"FE1": "CYA", "FE2": "CYB", "FE3": "CYC", "FE4": "CYD"}

#: F260: redox states of the [Fe2S2] (FES) and [Fe3S4] (F3S) clusters bound to
#: Cys, as they were derived (tools/fes_mcpb/, README of fes-mcpb).
#: Spin state: Carvalho & Swart, J. Chem. Inf. Model. 54 (2014) 613,
#: doi:10.1021/ci400718m, Table 1 (lowest computed state; for [Fe2S2]+ the
#: S = 1/2 of EPR, isoenergetic with S = 9/2). For [Fe3S4]+ Table 1 gives
#: S = 3/2 at 0.00 and S = 5/2 at 0.05 kcal/mol: M_S = 5/2 is taken because
#: with three high-spin Fe(III) (d5) a determinant that flips whole ions can
#: only give M_S = 5/2 or 15/2 (it is the usual BS stand-in for the
#: experimental S = 1/2; 3/2 cannot be built that way). High-spin multiplicity: all the d electrons
#: parallel (Fe(III) d5, Fe(II) d6 -> 5 and 4 unpaired). `flip`: Fe (1-based,
#: in the order of the model) whose spins flip in the broken-symmetry
#: determinant (in the reduced states, the Fe(II) of [Fe2S2]+ and the Fe(III)
#: of [Fe3S4]0). `model_charge`: that of the cluster with its thiolates, which
#: is also the charge of the site.
#: F304: in [Fe2S2]+ the Fe(II) is the Fe bound to the first two Cys of the
#: plant-type motif (Cys 41/46; Dugad, La Mar, Banci & Bertini, Biochemistry
#: 29 (1990) 2263, doi:10.1021/bi00461a009, NMR of the reduced Fd), which in
#: 1CZP is FE1, the first in the model (build_site.py sorts the Fe by name)
#: -> flip (1,). In [Fe2S2]2+ both Fe are Fe(III) and which one flips is a
#: choice. For [Fe3S4]0 no source at hand fixes which Fe of 7FD1 is the
#: Fe(III): flip (1,) there is our choice (F304).
FES_STATES: dict[tuple[str, str], dict] = {
    ("FES", "ox"): {"cluster": "[Fe2S2]2+", "S": "0", "mult": 1,
                    "hs_mult": 11, "flip": (2,), "n_fe": 2, "n_cys": 4,
                    "model_charge": -2},
    ("FES", "red"): {"cluster": "[Fe2S2]+", "S": "1/2", "mult": 2,
                     "hs_mult": 10, "flip": (1,), "n_fe": 2, "n_cys": 4,
                     "model_charge": -3},
    ("F3S", "ox"): {"cluster": "[Fe3S4]+", "S": "5/2", "mult": 6,
                    "hs_mult": 16, "flip": (1,), "n_fe": 3, "n_cys": 3,
                    "model_charge": -2},
    ("F3S", "red"): {"cluster": "[Fe3S4]0", "S": "2", "mult": 5,
                     "hs_mult": 15, "flip": (1,), "n_fe": 3, "n_cys": 3,
                     "model_charge": -3},
}

#: ZAFF centres rebuilt from ZAFF.prep: in each one the units add up to an
#: exact integer charge. Key = sorted ligand composition:
#:   C = Cys by SG, HE = His by ND1 (becomes HIE), HD = His by NE2 (becomes
#:   HID), D = monodentate Asp, W = water.
#: Value: (centre id, Zn unit, {class: [units in order]}).
#: 11 and 12 (two and three waters) are NOT here: ZAFF itself advises against
#: using them bonded.
ZAFF_CENTRES: dict[tuple, tuple] = {
    ("C", "C", "C", "C"): (1, "ZN1", {"C": ["CY1"] * 4}),
    ("C", "C", "C", "HE"): (2, "ZN2", {"C": ["CY2"] * 3, "HE": ["HE1"]}),
    ("C", "C", "C", "HD"): (3, "ZN3", {"C": ["CY3"] * 3, "HD": ["HD1"]}),
    ("C", "C", "HD", "HD"): (4, "ZN4", {"C": ["CY4"] * 2, "HD": ["HD2"] * 2}),
    ("C", "HD", "HD", "HD"): (5, "ZN5", {"C": ["CY5"], "HD": ["HD3"] * 3}),
    ("D", "D", "HE", "HE"): (8, "ZN8", {"D": ["AP1"] * 2, "HE": ["HE4"] * 2}),
    ("D", "HD", "HD", "HE"): (9, "ZN9", {"D": ["AP2"], "HD": ["HD8", "HD9"],
                                         "HE": ["HE5"]}),
    ("HD", "HD", "HD", "HD"): (10, "Z10", {"HD": ["HDD"] * 4}),
}
#: 3 His + water: the water can be H2O (centre 6) or OH- (centre 7), and that
#: is not visible in the crystal. --zn-water decides it.
ZAFF_WATER_CENTRES = {
    "h2o": (6, "ZN6", {"HD": ["HD4", "HD5"], "HE": ["HE2"], "W": ["WT1"]}),
    "oh": (7, "ZN7", {"HD": ["HD6", "HD7"], "HE": ["HE3"], "W": ["OH1"]}),
}
WATER_COMPOSITION = ("HD", "HD", "HE", "W")

#: standard AMBER state of each class (what 'protonate' forces, so that the
#: docking receptor PDB with hydrogens is consistent with the site). The classes
#: that are missing (BB = backbone O, X = Ser/Thr/Tyr/Asn/Gln/Met...) are left
#: alone: their state is not decided by the coordination.
CLASS_STATE = {"C": "CYM", "HE": "HIE", "HD": "HID", "D": "ASP", "E": "GLU",
                # T: Cys of a heme c thioether (no HG, not a bond to the metal)
                "T": "CYX"}

# --------------------------------------------------------------------------- #
# Site for MCPB.py (no published package)                                      #
# --------------------------------------------------------------------------- #
#: closed-shell metals: the charge and the spin are not a decision.
#: CAREFUL (F189/F190): Hg is here but has NO first-shell cutoff (see
#: NO_PUBLISHED_CUTOFF), so its site aborts in `generic_cutoff` before this
#: charge is used. Cd does have one since F190 (MESPEUS).
DEFAULT_CHARGE_SPIN = {"ZN": (2, 1), "MG": (2, 1), "CA": (2, 1),
                       "CD": (2, 1), "HG": (2, 1)}
#: first-shell cutoff (A) for the generic site, PER METAL (MCPB uses its own,
#: cut_off 2.8, on what we hand it: this decides which donors and which waters
#: go in). Source: Harding MM (2006), "Small revisions to predicted distances
#: around metal sites in proteins", Acta Cryst. D62, 678-682
#: (doi 10.1107/S0907444906014594), row "Maximum M-O distance accepted (A)"
#: of its Table 3 (p. 681). It is the only cutoff the work publishes; the text
#: calls it "an arbitrary definition" (Methods, p. 679), but it matches, once
#: rounded, the largest target M-O distance of its Table 4 (p. 682) plus the
#: 0.4 A with which Methods discards outliers ("A small number of observations
#: more than 0.4 A from each mean were excluded as outliers"): Zn/Fe/Co
#: 2.09 + 0.4 = 2.49; Cu 2.13 + 0.4 = 2.53; Ca 2.39 + 0.4 = 2.79; Na
#: 2.41 + 0.4 = 2.81; K 2.82 + 0.4 = 3.22. For Mg and Mn Table 3 is MORE
#: strict than that arithmetic (2.5 against 2.66 and 2.59): in Mg that maximum
#: is the backbone carbonyl O, the value without stars (the least reliable); in
#: Mn the carbonyl (no stars) and the water (2.19***) tie. Table 3 is used.
#: EXTRAPOLATION (scientific review, F189): that row is the threshold with which
#: Harding decides whether a CARBOXYLATE counts as bidentate (the longer M-O of
#: the pair), not a published first-shell cutoff; here it is also used for
#: water, carbonyl and the OH of Ser/Thr/Tyr, for which the paper gives no
#: threshold. The mean M-OH2 and M-Ocarboxylate of its Table 1 are almost equal
#: in all nine metals, so the number does not change, but the paper (p. 681)
#: notes that M-O distances of 2.6-3.0 A are "beyond the range that was counted
#: as bidentate coordination in Table 3" and are "very weakly bonding
#: interactions".
#: KNOWN LIMITATION (ANALISIS F189): at 2.5 A Cu(II) loses its long axial
#: ligands (Jahn-Teller). The footnote of Harding's Table 2 (p. 681) counts 151
#: observations of Cu-OH2 between 2.10 and 2.91 A and two Cu-N(imidazole) at
#: 2.23 and 2.59 A. Raising the Cu cutoff would change the model (coordination
#: number) and is not done on our own: the donors between the cutoff and
#: `warning_window(cutoff)` are WARNED about (2.9 A for the 2.5 A metals since
#: F190; it used to be CUTOFF_MCPB).
CUTOFF_O_HARDING = {"NA": 2.8, "MG": 2.5, "K": 3.2, "CA": 2.8, "MN": 2.5,
                    "FE": 2.5, "CO": 2.5, "CU": 2.5, "ZN": 2.5}
#: F190: the metals Harding 2006 does NOT cover. Source: Lin G-Y, Su Y-C,
#: Huang YL & Hsin K-Y (2024), "MESPEUS: a database of metal coordination
#: groups in proteins", Nucleic Acids Res. 52(D1), D483-D493
#: (doi 10.1093/nar/gkad1009), Table S1 of the supplementary material
#: ("Target distances (A) between a metal and donor atoms, along with the
#: number of observations in parentheses"). That table REPRODUCES Table 4 of
#: Harding 2006 for the nine metals both of them have (checked value by value)
#: and extends it to 40 metals, so the extrapolation is homogeneous with what
#: we already used. The bracketed values of that table are ESTIMATES from the
#: atomic radius (n < 5): they are not used.
#: Cutoff = max(M-O water, M-O Asp/Glu) + 0.4 A (the outlier margin of
#: Harding 2006, Methods p. 679, the same one as F189), rounded to one decimal
#: (the precision with which Harding publishes Table 3; ties round up).
#: VALIDATION of the criterion: applied to Harding's nine metals it reproduces
#: 8 of the 9 values of his Table 3 (Ca 2.8 - Mg 2.5 - Na 2.8 - K 3.2 - Fe 2.5
#: - Co 2.5 - Cu 2.5 - Zn 2.5) and only fails for Mn (it would give 2.6 against
#: 2.5). Those nine are NOT touched: they still come from Table 3.
#: A metal only enters if Table S1 measures (without brackets) at least two M-O
#: distances for it, one of them water or carboxylate; if those measurements
#: agree within 0.15 A (the worst water/carboxylate disagreement among Harding's
#: nine is 0.14 A, for Cu); if one of them has n >= 20 (the worst sampled of
#: those nine is Cu, with 22 for water); and if the resulting cutoff does not
#: exceed 3.2 A, the widest published one (K). What does not meet that is in
#: NO_PUBLISHED_CUTOFF with the reason. Values used (MESPEUS S1, water /
#: Asp-Glu / carbonyl, with n in parentheses):
#:   Li  1.97 (51) / 2.04 (18) / 2.10 (25)            -> 2.04 + 0.4 = 2.4
#:   Ni  2.09 (22) / 2.05 (20) / 2.08 (13)            -> 2.09 + 0.4 = 2.5
#:   Cd  2.42 (51) / 2.41 (71) / 2.32 (7)             -> 2.42 + 0.4 = 2.8
#:   Sr  2.59 (54) / 2.53 (52) / 2.49 (29)            -> 2.59 + 0.4 = 3.0
#:   Ba  2.80 (151) / [estimated] / 2.81 (6)          -> 2.80 + 0.4 = 3.2
#: (for Ba the consistency check is done by the carbonyl, which agrees with the
#: water to within 0.01 A; the cutoff ends up being that of K+, consistent with
#: the radius series Ca < Sr < Ba.)
#: LIMITS of this table (scientific review of F190):
#: - the cutoff comes from water/carboxylate but is applied to ALL the O
#:   columns. For Cd the source measures a longer O than the two that fix it
#:   (Ser/Thr 2.69, n=8), so there the effective margin is 0.11 A and not 0.4
#:   (it is the smallest in the table; the worst of Harding's is Mg, 0.24 with
#:   its carbonyl 2.26). For Li the carbonyl (2.10, n=25) leaves 0.30 A.
#:   Using the maximum of ALL the columns instead of water/carboxylate breaks
#:   the validation against Harding (Mg would give 2.7 and Mn 2.6): that is why
#:   it is not done.
#: - Ba is the only one of the five whose two measurements are in the source's
#:   worst resolution category (<= 2.0 A); it enters on n (151) and because 3.2
#:   is the same relative margin as the K+ already accepted in F189.
#: - the n >= 20 bar is not sharp: Li meets it through the water (51) although
#:   its cutoff is fixed by the carboxylate (18), and Al is left out with 17.
#:   The error is conservative (being left out = aborting).
#: - SCOPE: of these five, `--keep-ions` and `--dock-waters metal` only reach
#:   Ni and Cd (the only ones in s01_separate.SUPPORTED_IONS); Li, Sr and Ba
#:   only come in through `--metal-sites mcpb`.
CUTOFF_O_MESPEUS = {"LI": 2.4, "NI": 2.5, "CD": 2.8, "SR": 3.0, "BA": 3.2}
CUTOFF_O_GENERIC = {**CUTOFF_O_HARDING, **CUTOFF_O_MESPEUS}
#: N and S: Harding 2006 publishes no cutoff (his Table 3 is about bidentate
#: carboxylates, M-O only) and these are NOT per metal. The long-standing values
#: are kept, bounded with the same Table 4 + 0.4 A: the largest target M-N
#: distance is Mn 2.21 (2.61 with the margin) and the largest M-S is Mn 2.35
#: (2.75). 2.5 A for N is stricter than that arithmetic; 2.8 A for S EXCEEDS it
#: by 0.05 A: the historical value is kept (it also matches the cut_off of
#: MCPB.py), it does not come from the source.
#: LIMIT OF THE SOURCE (scientific review, F189): Table 4 gives "-" for M-N and
#: M-S of Ca, Mg, Na and K, so for the hard cations these two cutoffs have no
#: backing in Harding 2006; only Mn, Fe, Co, Cu and Zn do. Related datum from
#: his Table 1 (p. 680): the CSD mean for Na-S(thiolate) is 2.88(8) A with 10
#: observations, ABOVE these 2.8.
CUTOFF_N_GENERIC = 2.5
CUTOFF_S_GENERIC = 2.8
#: F190: where MESPEUS DOES measure the N(His) and the S(Cys) of a new metal,
#: that metal's cutoff comes from there with the same 0.4 A margin (and not from
#: the global value, which for that metal would have no source). MESPEUS S1,
#: N His / S Cys:
#:   Ni  2.14 (68) -> 2.5   |  2.25 (33) -> 2.7
#:   Cd  2.31 (29) -> 2.7   |  2.54 (17) -> 2.9   (n comparable to Harding's
#:                                        for the S of Mn and Co, 11 each)
#: Li, Sr and Ba have neither measurement (they are estimates in the source):
#: they keep the global values, which for them have no backing, just as happens
#: with Ca, Mg, Na and K (note above).
CUTOFF_N_MESPEUS = {"NI": 2.5, "CD": 2.7}
CUTOFF_S_MESPEUS = {"NI": 2.7, "CD": 2.9}
#: F190: what was looked up for the MCPB_METALS metals that still have NO
#: cutoff, with the MESPEUS datum (Table S1) that rules it out. It is printed on
#: abort: the parameter is missing because there is no source to back it, not
#: because nobody looked. Also read, without finding a cutoff for them:
#: Harding (2004), Acta Cryst. D60, 849-859 (covers the same 8 metals);
#: Bazayeva, Andreini & Rosato (2024), Acta Cryst. D80, 362-376 (Na, K, Mg,
#: Ca, Mn, Fe, Ni, Cu, Zn: it only adds Ni, with the same result);
#: Zheng et al. (2014), Nat. Protoc. 9, 156-170 and (2017), Acta Cryst. D73,
#: 223-233 (CheckMyMetal: the same ten, + Rb/Sr/Ba in words only).
NO_PUBLISHED_CUTOFF = {
    "AG": "measures no M-O distance at all (water n=3 and carboxylate n=1 are "
          "estimates); only N His 2.25 (n=13) and S Cys 2.35 (n=12)",
    "AL": "measures Al-O water 2.04 (n=17) and carboxylate 1.96 (n=9), which "
          "are consistent, but neither reaches the 20 observations of the "
          "worst sampled metal in Harding (Cu, 22)",
    "AU": "Au-O water 2.65 (n=22) and carbonyl 2.45 (n=8) differ by 0.20 A "
          "(more than Harding's worst disagreement, Cu 0.14) and the "
          "carboxylate is not measured: there is no single cutoff (Au(I) is "
          "linear)",
    "CR": "measures no M-O distance at all (water n=3, carboxylate n=2)",
    "HG": "Hg-O water 2.83 (n=22) and carboxylate 2.90 (n=5) would give 3.3 A, "
          "wider than the widest published cutoff (K, 3.2 A): those O are not "
          "a comparable first shell. Hg(II) coordinates S (2.32, n=44) and is "
          "linear (Rulisek & Vondrasek 1998, J. Inorg. Biochem. 71, 115-127, "
          "abstract): an Hg site has to be built with 'molechestra mcpb'",
    "MO": "of the five O columns it only measures the water (2.29, n=9); "
          "carboxylate and carbonyl are estimates (the S Cys is measured: "
          "2.63, n=6, but the O cutoff is the one that decides). Biological Mo "
          "comes in cofactors (MoCo, FeMo-co), where the first shell is not "
          "that of a monatomic cation",
    "PB": "Pb-O water 2.77 (n=7) and carboxylate 2.57 (n=51) differ by 0.20 A: "
          "there is no single cutoff (the Pb(II) lone pair gives very "
          "different coordinations)",
    "PD": "of the O columns it only measures the water (2.32, n=6): the N His "
          "(2.19, n=13) and the S Cys (2.38, n=23) are measured, but the O "
          "cutoff is the one that decides",
    "PT": "measures no M-O distance at all (water n=3, the rest n=0)",
    "V": "V-O water 2.07 (n=6) and carboxylate 2.09 (n=10) agree, but neither "
         "reaches 20 observations (and both come from the source's worst "
         "resolution category, <= 2.0 A); besides, biological V appears as "
         "vanadate/vanadyl or in FeV-co",
}
#: cut_off (A) with which MCPB.py builds the site (that of the official
#: tutorial inputs, e.g. 4ZF6.in): up to here what was left out is WARNED about
CUTOFF_MCPB = 2.8
#: the widest published cutoff (K-O and Ba-O, 3.2 A). A metal without a source
#: that has no donor closer than this changes no decision: there the missing
#: parameter is not needed (it warns, it does not abort).
MAX_PUBLISHED_CUTOFF = max(CUTOFF_O_GENERIC.values())
#: outlier margin of Harding 2006 (Methods, p. 679): "A small number of
#: observations more than 0.4 A from each mean were excluded as outliers". It is
#: what turns a target distance into a cutoff (F189, F190).
OUTLIER_MARGIN = 0.4


def warning_window(cutoff: float) -> float:
    """How far out a donor left outside the first shell is WARNED about.

    It used to be the `cut_off` of MCPB.py (2.8 A), but with a cutoff wider than
    that (K-O and Ba-O 3.2; Sr-O 3.0; Cd-S 2.9) that band was EMPTY and the
    first discarded donor was again lost in silence (scientific review of F190,
    REVISAR 2). Now it also reaches one outlier margin beyond the cutoff. This
    is an implementation judgement (how far one looks in order to warn), not a
    bonding criterion: it does not change who enters the site."""
    return max(CUTOFF_MCPB, cutoff + OUTLIER_MARGIN)


def generic_cutoff(metal: str, stage: str = "separate",
                    detail: str = "") -> dict[str, float]:
    """First-shell cutoffs (A) of `metal` (symbol), per donor element.

    ABORTS if there is no published cutoff for that metal: with another number
    it changes who enters the first shell, and molechestra does not invent
    parameters."""
    el = (metal or "").strip().upper()
    if el not in CUTOFF_O_GENERIC:
        raise StageError(
            f"[{stage}] there is no published first-shell cutoff for {el}. "
            "The ones molechestra uses come from Harding (2006), Acta Cryst. D62, "
            "678-682, Table 3 ('Maximum M-O distance accepted'), for "
            f"{', '.join(sorted(CUTOFF_O_HARDING))}, and from MESPEUS (Lin et "
            "al. 2024, Nucleic Acids Res. 52, D483-D493, Table S1) for "
            f"{', '.join(sorted(CUTOFF_O_MESPEUS))}."
            + (f"\n  For {el} it was looked up and it is not enough: MESPEUS "
               f"{NO_PUBLISHED_CUTOFF[el]} (F190)."
               if el in NO_PUBLISHED_CUTOFF else "")
            + (f"\n  Near that metal: {detail}." if detail else "")
            + f"\n  With another cutoff it changes who coordinates the {el}, "
            "and with that the protonation, the MCPB.py site and the receptor "
            "waters: molechestra does not invent it.\n"
            f"  Options: remove the {el} from the structure; run without "
            "--keep-ions (or with --mcpb-metals without that element) if the "
            "metal does not take part; build the site by hand with "
            "'molechestra mcpb'; or add its cutoff to metalsites.CUTOFF_O_GENERIC "
            "citing the source.")
    return {"N": CUTOFF_N_MESPEUS.get(el, CUTOFF_N_GENERIC),
            "O": CUTOFF_O_GENERIC[el],
            "S": CUTOFF_S_MESPEUS.get(el, CUTOFF_S_GENERIC)}


def ion_cutoff(ion, candidates: list, stage: str) -> dict[str, float] | None:
    """First-shell cutoffs of an ion from the crystal (NON-bonded model).

    If the metal has no published cutoff and there is NO candidate closer than
    `MAX_PUBLISHED_CUTOFF`, it returns None with a warning: no citable cutoff
    would have counted it, so there is no decision to take. If there is one, it
    ABORTS.

    `candidates` are the atoms THIS stage decides about (in protonate, the
    donors with a fixed state; in recprep, the waters), not every neighbour of
    the metal: the warning says that, not that the metal coordinates nothing."""
    el = _elem(ion)
    if el in CUTOFF_O_GENERIC:
        return generic_cutoff(el, stage)
    near = [f"{a.resname}{a.resseq}@{a.name} at {_d(a, ion):.2f} A"
             for a in candidates if _d(a, ion) <= MAX_PUBLISHED_CUTOFF]
    if near:
        generic_cutoff(el, stage, "; ".join(near[:8]))
    LOG.warning("%s: %s %s%d has no published first-shell cutoff "
                "(neither Harding 2006 nor MESPEUS 2024 gives one for %s), but "
                "none of the atoms "
                "this stage decides about is closer than %.1f A (the widest "
                "cutoff in that table): there is nothing to decide and it is "
                "left as it is. CAREFUL: it may be coordinated by other atoms "
                "(backbone carbonyl, Ser/Thr, another HETATM) that are not "
                "looked at here.",
                stage, ion.resname, ion.chain, ion.resseq, el,
                MAX_PUBLISHED_CUTOFF)
    return None


def _generic_class(at) -> str:
    rn, n = at.resname, at.name
    if rn in ("CYS", "CYM", "CYX") and n == "SG":
        return "C"
    if rn in ("HIS", "HID", "HIE", "HIP"):
        return {"ND1": "HE", "NE2": "HD"}.get(n, "X")
    if rn in ("ASP", "ASH") and n in ("OD1", "OD2"):
        return "D"
    if rn in ("GLU", "GLH") and n in ("OE1", "OE2"):
        return "E"
    if rn in CRYSTAL_WATER_NAMES:
        return "W"
    if n == "O":
        return "BB"
    return "X"


def mcpb_site(metal, protein: list, waters: list, charge: int,
               mult: int) -> Site:
    """Site of a monatomic metal, to be built with MCPB.py + Psi4. The unit
    names are decided by MCPB (in 'param'); here only the first shell is
    recorded, so that 'protonate' fixes the states and the geometry."""
    elem = _elem(metal)
    cutoffs = generic_cutoff(elem)
    ligands, residues, consume = [], [], [list(_key(metal)) + [metal.resname]]
    residues.append({"resname": metal.resname,
                     "atoms": [{"name": metal.name.strip(), "element": elem,
                                "x": metal.x, "y": metal.y, "z": metal.z}]})
    doubtful, unbonded = [], []
    for a in protein + waters:
        e = _elem(a)
        if e not in cutoffs:
            continue
        if _d(a, metal) > cutoffs[e]:
            # F189: whatever falls between the cutoff and the cut_off of
            # MCPB.py used to be discarded in SILENCE (the heme already warned
            # about the same thing)
            if _d(a, metal) <= warning_window(cutoffs[e]):
                doubtful.append(f"{a.resname}{a.resseq}@{a.name} at "
                               f"{_d(a, metal):.2f} A")
            continue
        if _d(a, metal) > CUTOFF_MCPB:
            # F190 (scientific review, REVISAR 1): with a cutoff wider than the
            # cut_off we write out for MCPB.py (Cd-S 2.9; Sr-O 3.0; K-O and
            # Ba-O 3.2) this donor enters the site and the protonation, but
            # MCPB will NOT bond it
            unbonded.append(f"{a.resname}{a.resseq}@{a.name} at "
                              f"{_d(a, metal):.2f} A")
        c = _generic_class(a)
        if c == "W":
            residues.append({"resname": "WAT", "atoms": [
                {"name": "O", "element": "O", "x": a.x, "y": a.y, "z": a.z}]})
            consume.append(list(_key(a)) + [a.resname])
            ligands.append({"clase": "W", "unidad": None, "atom": "O",
                             "residuo_extra": len(residues) - 1,
                             "metal_residuo": 0, "metal_atom": metal.name.strip(),
                             "dist": round(_d(a, metal), 3)})
            continue
        ligands.append({"chain": a.chain, "resseq": a.resseq,
                         "icode": (a.icode or "").strip(),
                         "resname_cristal": a.resname, "clase": c,
                         "unidad": None, "atom": a.name,
                         "metal_residuo": 0, "metal_atom": metal.name.strip(),
                         "dist": round(_d(a, metal), 3)})
    if doubtful:
        LOG.warning(
            "separate: %s %s%d: these are LEFT OUT of the first shell "
            "(published cutoffs, Harding 2006 / MESPEUS 2024: O %.1f A, "
            "N %.1f A, S %.1f A) but lie within the %.1f A that are looked at "
            "in order to warn (the cut_off of MCPB.py or the cutoff + %.1f A): "
            "%s. The site comes out WITHOUT them. If "
            "one of them is a real ligand (a long axial of Cu2+, an almost "
            "bidentate carboxylate), it has to be built with 'molechestra mcpb' and "
            "a hand-written input.", metal.resname, metal.chain,
            metal.resseq, cutoffs["O"], cutoffs["N"], cutoffs["S"],
            max(warning_window(c) for c in cutoffs.values()), OUTLIER_MARGIN,
            "; ".join(doubtful))
    if unbonded:
        LOG.warning(
            "separate: %s %s%d: these donors DO enter the first shell "
            "(published cutoff of the metal) but are further away than the "
            "cut_off with which molechestra builds the MCPB.py input (%.1f A): %s. "
            "MCPB.py will NOT bond them, even though 'protonate' fixes their "
            "state (a Cys like that ends up CYM with no bond to the metal). If "
            "the bond is real, the site has to be built with 'molechestra mcpb' and "
            "a hand-written input with a larger cut_off.", metal.resname,
            metal.chain, metal.resseq, CUTOFF_MCPB, "; ".join(unbonded))
    comp = "/".join(sorted(l["clase"] for l in ligands)) or "no ligands"
    LOG.info("separate: %s %s%d -> site for MCPB.py + Psi4 (charge %+d, "
             "multiplicity %d; first shell %s)", metal.resname,
             metal.chain, metal.resseq, charge, mult, comp)
    s = Site(package="mcpb",
              description=f"{elem} {charge:+d} (MCPB.py + Psi4; {comp})",
              charge=charge, residues=residues, ligands=ligands,
              consume=consume)
    s.residues[0]["carga_metal"] = charge
    s.residues[0]["multiplicidad"] = mult
    return s


def parse_per_element(spec: str | None, flag: str) -> dict[str, int]:
    """'FE=3,CU=2' -> {'FE': 3, 'CU': 2}."""
    out = {}
    for tok in str(spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            el, v = tok.split("=")
            out[el.strip().upper()] = int(v)
        except ValueError:
            raise StageError(f"[separate] {flag} is malformed: '{tok}'. "
                             f"Format: 'FE=3,CU=2'.")
    return out

#: monatomic metals that molechestra's automatic site builder sends to MCPB.py. NOT
#: "the ones MCPB knows" (that is metal_elements.MCPB_CATIONS, wider): these
#: are the ones molechestra can build without a hand-written input (F369).
MCPB_METALS ={"ZN", "MG", "CA", "MN", "FE", "CO", "NI", "CU", "CD", "HG",
                "MO", "V", "CR", "AL", "PT", "PD", "AG", "AU", "PB", "SR",
                "BA", "LI", "NA", "K"}

#: units that are amino acids (so that 'analyze' counts them as protein)
AMINO_ACID_UNITS = frozenset(
    ["CYA", "CYB", "CYC", "CYD"]
    + [u for pq in PACKAGES.values() for u in pq.get("aminoacidos", [])]
    + [u for _, _, m in list(ZAFF_CENTRES.values())
       + list(ZAFF_WATER_CENTRES.values())
       for c, us in m.items() if c != "W" for u in us])


@dataclass
class Site:
    package: str
    description: str
    charge: int
    #: residues that enter the complex besides the protein (metal, water)
    residues: list = field(default_factory=list)     # {resname, atoms:[...]}
    #: protein residues that coordinate
    ligands: list = field(default_factory=list)     # {chain,resseq,icode,...}
    #: crystal resnames/keys the site consumes (they are not "discarded")
    consume: list = field(default_factory=list)
    #: user-provided parameters (metal_external): the package spec tleap loads
    external: dict | None = None

    def to_dict(self) -> dict:
        out = {"paquete": self.package, "descripcion": self.description,
               "carga": self.charge, "residuos": self.residues,
               "ligandos": self.ligands, "consume": self.consume}
        if self.external:
            out["paquete_externo"] = self.external
        return out


def _d(a, b) -> float:
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


def _key(at) -> reskey.ResKey:
    """F408: the identity of the residue an atom belongs to."""
    return reskey.of(at)


def _elem(at) -> str:
    return (at.element or at.name[:1]).strip().upper()


# --------------------------------------------------------------------------- #
# Fe4S4                                                                        #
# --------------------------------------------------------------------------- #
def name_fe4s4(fes: list, ss: list) -> tuple[dict, dict, float]:
    """Assigns FE1..FE4 / SK..SN to the crystal atoms.

    The SF4 unit is an ASYMMETRIC cubane: each Fe-S pair has its own r0 (2.22 or
    2.35 A) depending on the types. The 24 ways of numbering the Fe are tried
    (the S follow on their own: each S is named after the Fe opposite it) and
    the one that best reproduces the crystal distances is kept.
    Returns ({crystal Fe -> name}, {crystal S -> name}, rmsd in A)."""
    if len(fes) != 4 or len(ss) != 4:
        raise StageError("[separate] an SF4 has to have 4 Fe and 4 S.")
    opposite = {}
    for s in ss:
        far = max(fes, key=lambda f: _d(f, s))
        opposite[id(s)] = far
    if len({id(f) for f in opposite.values()}) != 4:
        raise StageError("[separate] the geometry of the SF4 is not that of a "
                         "cubane (two S have the same Fe opposite them).")
    best = None
    for perm in itertools.permutations(["FE1", "FE2", "FE3", "FE4"]):
        fe_name = {id(f): n for f, n in zip(fes, perm)}
        s_name = {id(s): S_OPPOSITE[fe_name[id(opposite[id(s)])]] for s in ss}
        err, n = 0.0, 0
        for f in fes:
            for s in ss:
                if opposite[id(s)] is f:
                    continue                     # they are not bonded
                r0 = R0_FES[(FE_TYPE[fe_name[id(f)]], S_TYPE[s_name[id(s)]])]
                err += (_d(f, s) - r0) ** 2
                n += 1
        if best is None or err < best[0]:
            best = (err, fe_name, s_name, n)
    err, fe_name, s_name, n = best
    return fe_name, s_name, math.sqrt(err / n)


def _fe4s4_site(res_atoms: list, protein: list) -> Site | None:
    fes = [a for a in res_atoms if _elem(a) == "FE"]
    ss = [a for a in res_atoms if _elem(a) == "S"]
    if len(fes) != 4 or len(ss) != 4 or len(res_atoms) != 8:
        return None
    sgs = [a for a in protein if a.name == "SG" and a.resname in
           ("CYS", "CYM", "CYX")]
    cys_of = {}
    for f in fes:
        near = [s for s in sgs if _d(s, f) <= CUTOFF_FE_SG]
        if len(near) != 1:
            LOG.info("separate: %s %s%d: the Fe %s has %d Cys closer than "
                     "%.1f A; the Fe4S4(Cys)4 package does not apply.",
                     res_atoms[0].resname, res_atoms[0].chain,
                     res_atoms[0].resseq, f.name, len(near), CUTOFF_FE_SG)
            return None
        cys_of[id(f)] = near[0]
    if len({_key(c) for c in cys_of.values()}) != 4:
        return None
    fe_name, s_name, rmsd = name_fe4s4(fes, ss)
    res0 = res_atoms[0]
    atoms = ([{"name": fe_name[id(f)], "element": "FE", "x": f.x, "y": f.y,
               "z": f.z} for f in fes]
             + [{"name": s_name[id(s)], "element": "S", "x": s.x, "y": s.y,
                 "z": s.z} for s in ss])
    atoms.sort(key=lambda a: a["name"])
    ligands = []
    for f in fes:
        c = cys_of[id(f)]
        ligands.append({"chain": c.chain, "resseq": c.resseq,
                         "icode": (c.icode or "").strip(),
                         "resname_cristal": c.resname, "clase": "C",
                         "unidad": FE_CYS[fe_name[id(f)]], "atom": "SG",
                         "metal_residuo": 0, "metal_atom": fe_name[id(f)],
                         "dist": round(_d(c, f), 3)})
    LOG.info("separate: %s %s%d -> BONDED Fe4S4(Cys)4 site (package "
             "fe4s4-swart, [Fe4S4]2+). Fe numbering chosen by "
             "geometry: Fe-S rmsd against the model %.3f A.", res0.resname,
             res0.chain, res0.resseq, rmsd)
    LOG.warning("separate: the Fe4S4 package is for the cluster in the "
                "[Fe4S4]2+ state (the resting one of most ferredoxins). "
                "If yours is reduced (1+) or an oxidised HiPIP (3+), the "
                "charges do not apply.")
    return Site(package="fe4s4-swart",
                 description="[Fe4S4(SCys)4]2- bonded (Carvalho & Swart 2014)",
                 charge=-2,
                 residues=[{"resname": "SF4", "atoms": atoms}],
                 ligands=ligands,
                 consume=[list(_key(res0)) + [res0.resname]])


# --------------------------------------------------------------------------- #
# Fe2S2 / Fe3S4 (F260)                                                         #
# --------------------------------------------------------------------------- #
#: package of each (cluster, state). Derived with MCPB.py + Psi4 in the
#: broken-symmetry state of FES_STATES (tools/fes_mcpb/, README of the metal
#: directory). A package is usable only if its directory has site.json.
FES_PACKAGES = {("FES", "ox"): "fe2s2-ox-mcpb", ("FES", "red"): "fe2s2-red-mcpb",
                ("F3S", "ox"): "fe3s4-ox-mcpb", ("F3S", "red"): "fe3s4-red-mcpb"}
FES_STATE_NAMES = ("ox", "red")


def _register_fes_packages() -> None:
    """Adds to PACKAGES the Fe-S packages whose site.json exists (written by
    tools/fes_mcpb/make_package.py from the MCPB output)."""
    for name in FES_PACKAGES.values():
        f = METAL_DIR / name / "site.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        PACKAGES[name] = {
            "dir": name, "prep": [], "mol2": [tuple(x) for x in s["mol2"]],
            "aminoacidos": list(s["aminoacidos"]), "frcmod": list(s["frcmod"]),
            "tipos": [tuple(x) for x in s["tipos"]], "cita": s["cita"],
            "ff_origin": "ff14SB",
            # the LJ of the Fe is the IOD of Fe3+ for TIP3P (MCPB.py)
            "agua": "tip3p", "fes": s}


_register_fes_packages()


def _mol2_xyz(path: Path) -> dict[str, tuple[float, float, float]]:
    """{name: (x, y, z)} of the atoms of a .mol2."""
    out, inside = {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@<TRIPOS>"):
            inside = line.strip() == "@<TRIPOS>ATOM"
            continue
        p = line.split()
        if inside and len(p) >= 6:
            out[p[1]] = (float(p[2]), float(p[3]), float(p[4]))
    return out


def _signed_volume(a, b, c, o) -> float:
    """(a - o) . ((b - o) x (c - o)), with a, b, c, o as (x, y, z)."""
    u = [a[i] - o[i] for i in range(3)]
    v = [b[i] - o[i] for i in range(3)]
    w = [c[i] - o[i] for i in range(3)]
    return (u[0] * (v[1] * w[2] - v[2] * w[1])
            - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]))


def _xyz(a) -> tuple[float, float, float]:
    return (a.x, a.y, a.z)


def _fes_label(c) -> str:
    return f"{c.chain}:{c.resseq}{(c.icode or '').strip()}"


def name_fes(fes: list, ss: list, sgs: list, pq: dict, lbl: str,
             order: list | None = None) -> tuple[dict, dict, dict, float]:
    """Assigns the package names to the crystal Fe, S and Cys of an
    Fe2S2/Fe3S4 BY THE PROTEIN ENVIRONMENT (F300), not by geometry.

    The model is asymmetric (each Fe, sulfide and Cys unit has its own charges
    and r0), so the identity of each atom has to be transferred to the
    homologous atom. Criterion:
    - Cys: the Cys bound to the cluster (SG <= CUTOFF_FE_SG of an Fe) are
      ranked in sequence order (or in the order of `order`, --fes-cys); the
      k-th one gets the Cys unit of the k-th Cys of the derivation crystal
      (site.json "cys" with its resseq).
    - Fe: each crystal Fe gets the name of the package Fe whose Cys have the
      same ranks (in 1CZP FE1 holds the 1st and 2nd Cys, FE2 the 3rd and 4th;
      in 7FD1 FE4 the 1st, FE3 the 2nd, FE1 the 3rd). Another pattern aborts:
      molechestra does not guess where the asymmetric charges go.
    - S: the bonded topology of the model (each sulfide bonded to the Fe of
      fe_s_r0) and, where it leaves a choice (the two mu2-S of the Fe2S2, a
      mirror pair), the handedness of each sulfide with respect to its Fe and
      the SG of the 1st Cys, as in the derivation crystal (the .mol2 of the
      package keep its coordinates).

    Returns ({id Fe: name}, {id S: name}, {id SG: Cys entry of site.json},
    rmsd of the Fe-S against r0 in A). None if the cluster is not bound to
    Cys as the model (count per Fe); StageError if the Fe-S topology or the
    binding pattern does not match, or `order` is not the bound Cys."""
    s = pq["fes"]
    r0 = s["fe_s_r0"]
    pairs = [tuple(k.split("-")) for k in r0]
    fe_names = sorted({a for a, _ in pairs})
    s_names = sorted({b for _, b in pairs})
    if len(fes) != len(fe_names) or len(ss) != len(s_names):
        raise StageError(f"[separate] the cluster has {len(fes)} Fe and "
                         f"{len(ss)} S; the model {len(fe_names)} and "
                         f"{len(s_names)}.")
    # Fe-S topology first: some numbering must bond as the model
    if not any(all(_d(fm[a], sm[b]) <= CUTOFF_FE_SG for a, b in pairs)
               for fm in (dict(zip(fe_names, p))
                          for p in itertools.permutations(fes))
               for sm in (dict(zip(s_names, p))
                          for p in itertools.permutations(ss))):
        raise StageError("[separate] no numbering of the cluster atoms "
                         "reproduces the Fe-S bonds of the model (every bonded "
                         f"Fe-S <= {CUTOFF_FE_SG} A).")
    # 1. the Cys of each crystal Fe
    model = sorted(s["cys"], key=lambda c: c["resseq"])
    want = {fn: sum(c["fe"] == fn for c in model) for fn in fe_names}
    bound = {id(f): sorted((a for a in sgs if _d(a, f) <= CUTOFF_FE_SG),
                           key=_key) for f in fes}
    allc = [c for f in fes for c in bound[id(f)]]
    if (sorted(len(v) for v in bound.values()) != sorted(want.values())
            or len({_key(c) for c in allc}) != len(allc)):
        return None
    # 2. rank of each bound Cys
    deriv = (f"{s.get('derivacion', {}).get('pdb', '?').removesuffix('.pdb')}"
             f" {s.get('derivacion', {}).get('chain', '')}").strip()
    pattern = "; ".join(
        f"{fn} <- " + ", ".join(f"Cys {c['resseq']} (#{i + 1})"
                                for i, c in enumerate(model) if c["fe"] == fn)
        for fn in fe_names)
    how = ("  If you know which Cys of your protein plays the role of each "
           "Cys of the derivation (homologous positions), give them in that "
           "order: --fes-cys CHAIN:NUM,CHAIN:NUM,... (one --fes-cys per "
           "cluster). Otherwise: --ignore-het --metal-sites off, or "
           "'molechestra mcpb' with a hand-written input.")
    if order is not None:
        keys = [(ch, int(n)) for ch, n in order]
        got = {(c.chain, c.resseq): c for c in allc}
        if len(got) != len(allc):
            raise StageError(
                f"[separate] {lbl}: two Cys bound to the cluster share chain "
                "and number (insertion codes); --fes-cys cannot tell them "
                "apart. Renumber the structure.")
        if sorted(keys) != sorted(got):
            raise StageError(
                f"[separate] {lbl}: --fes-cys "
                f"{','.join(f'{ch}:{n}' for ch, n in keys)} are not the Cys "
                "bound to the cluster ("
                + ", ".join(_fes_label(c) for c in sorted(allc, key=_key))
                + ").")
        ranked = [got[k] for k in keys]
    else:
        if len({c.chain for c in allc}) > 1:
            raise StageError(
                f"[separate] {lbl}: the Cys bound to the cluster are in more "
                "than one chain ("
                + ", ".join(_fes_label(c) for c in sorted(allc, key=_key))
                + "): the sequence order that assigns the asymmetric "
                f"charges of the package (F300; derivation {deriv}: "
                f"{pattern}) is not defined.\n" + how)
        ranked = sorted(allc, key=_key)
    rank = {id(c): i for i, c in enumerate(ranked)}
    # 3. Fe by the ranks of its Cys
    model_fe = {frozenset(i for i, c in enumerate(model) if c["fe"] == fn): fn
                for fn in fe_names}
    fe_name = {}
    for f in fes:
        k = frozenset(rank[id(c)] for c in bound[id(f)])
        if k not in model_fe:
            here = "; ".join(
                f"{f2.name} <- " + ", ".join(
                    f"{_fes_label(c)} ({rank[id(c)] + 1})"
                    for c in sorted(bound[id(f2)], key=lambda c: rank[id(c)]))
                for f2 in fes)
            raise StageError(
                f"[separate] {lbl}: the Cys that bind each Fe are not at the "
                "positions of the derivation, so the asymmetric charges of "
                f"the package (F300) have no homologous place. Derivation "
                f"{deriv}: {pattern}. Here (position in "
                f"{'--fes-cys' if order is not None else 'sequence'}): "
                f"{here}.\n" + how)
        fe_name[id(f)] = model_fe[k]
    cys_of = {id(c): model[rank[id(c)]] for c in allc}
    by_fe = {n: f for f in fes for n in [fe_name[id(f)]]}
    # 4. sulfides: bonded topology, then handedness against the derivation
    base = METAL_DIR / pq["dir"]
    dxyz = _mol2_xyz(base / f"{s['unit']}.mol2")
    dsg = _mol2_xyz(base / f"{model[0]['unit']}.mol2")["SG"]
    sg0 = _xyz(ranked[0])
    s_fe = {sn: sorted(a for a, b in pairs if b == sn) for sn in s_names}
    cands = []
    for p in itertools.permutations(ss):
        sm = dict(zip(s_names, p))
        if all(_d(by_fe[a], sm[b]) <= CUTOFF_FE_SG for a, b in pairs):
            cands.append(sm)
    if len(cands) > 1:
        def hand(sn, xyz_fe, xyz_s, xyz_sg):
            a, b = s_fe[sn][:2]
            return _signed_volume(xyz_fe(a), xyz_fe(b), xyz_sg, xyz_s) > 0
        ref = {sn: hand(sn, lambda n: dxyz[n], dxyz[sn], dsg)
               for sn in s_names}
        cands = [sm for sm in cands if all(
            hand(sn, lambda n: _xyz(by_fe[n]), _xyz(sm[sn]), sg0) == ref[sn]
            for sn in s_names)]
    if len(cands) != 1:
        raise StageError(f"[separate] {lbl}: the sulfides of the cluster "
                         "cannot be told apart by their bonds and their "
                         "handedness with respect to the Fe and the 1st Cys "
                         f"({len(cands)} numberings fit).")
    sm = cands[0]
    err = sum((_d(by_fe[a], sm[b]) - r0[f"{a}-{b}"]) ** 2 for a, b in pairs)
    return (fe_name, {id(a): n for n, a in sm.items()}, cys_of,
            math.sqrt(err / len(pairs)))


def _fes_site(res_atoms: list, protein: list, state: str,
              fes_cys: list | None = None,
              used: set | None = None) -> Site | None:
    """Bonded [Fe2S2](Cys)4 / [Fe3S4](Cys)3 site with the derived package of
    `state` (F260). None if the cluster is not bound as the model (one Cys per
    Fe in Fe3S4, two in Fe2S2). `fes_cys`: the lists of --fes-cys; the one
    whose Cys are those of this cluster fixes their order (F300); its index
    goes to `used`, so that detect can refuse one that matched nothing."""
    res0 = res_atoms[0]
    rn = res0.resname
    name = FES_PACKAGES[(rn, state)]
    pq = PACKAGES[name]
    s = pq["fes"]
    fes = [a for a in res_atoms if _elem(a) == "FE"]
    ss = [a for a in res_atoms if _elem(a) == "S"]
    if len(fes) + len(ss) != len(res_atoms):
        return None
    sgs = [a for a in protein if a.name == "SG" and a.resname in
           ("CYS", "CYM", "CYX")]
    lbl = f"{rn} {res0.chain}{res0.resseq}"
    near = {(a.chain, a.resseq) for a in sgs
            if any(_d(a, f) <= CUTOFF_FE_SG for f in fes)}
    hits = [i for i, o in enumerate(fes_cys or []) if set(o) & near]
    if len(hits) > 1:
        raise StageError(f"[separate] {lbl}: {len(hits)} --fes-cys name Cys "
                         "of this cluster; give one per cluster.")
    order = fes_cys[hits[0]] if hits else None
    if hits and used is not None:
        used.add(hits[0])
    named = name_fes(fes, ss, sgs, pq, lbl, order)
    if named is None:
        LOG.info("separate: %s: its Fe are not bound to Cys as the model "
                 "(%s); the package %s does not apply.", lbl,
                 ", ".join(f"{c['fe']}-Cys {c['resseq']}" for c in s["cys"]),
                 name)
        return None
    fe_name, s_name, cys_of, rmsd = named
    ligands = []
    for c in sorted((a for a in sgs if id(a) in cys_of), key=_key):
        u = cys_of[id(c)]
        f = next(x for x in fes if fe_name[id(x)] == u["fe"])
        ligands.append({"chain": c.chain, "resseq": c.resseq,
                        "icode": (c.icode or "").strip(),
                        "resname_cristal": c.resname, "clase": "C",
                        "unidad": u["unit"], "atom": "SG",
                        "metal_residuo": 0, "metal_atom": u["fe"],
                        "dist": round(_d(c, f), 3), "r0": u["r0"],
                        "cys_derivacion": u["resseq"]})
    atoms = ([{"name": fe_name[id(f)], "element": "FE", "x": f.x, "y": f.y,
               "z": f.z} for f in fes]
             + [{"name": s_name[id(x)], "element": "S", "x": x.x, "y": x.y,
                 "z": x.z} for x in ss])
    atoms.sort(key=lambda a: a["name"])
    st = FES_STATES[(rn, state)]
    deriv = s.get("derivacion", {}).get("pdb", "?").removesuffix(".pdb")
    model = sorted(s["cys"], key=lambda c: c["resseq"])
    # F304 (scientific review): the Fe flipped in the package is the one its
    # QM flipped (site.json), which has to be that of FES_STATES; in [Fe2S2]+
    # it has to be the Fe of the 1st and 2nd Cys (the Fe(II), Dugad 1990)
    pflip = tuple(s.get("derivacion", {}).get("qm", {})
                  .get("broken_symmetry", {}).get("flip", st["flip"]))
    if pflip != tuple(st["flip"]):
        raise StageError(
            f"[separate] {lbl}: the package {name} was derived flipping Fe "
            f"{list(pflip)} and molechestra expects {list(st['flip'])} for this "
            "state (FES_STATES, F304): its charges put the "
            f"{'Fe(II)' if rn == 'FES' else 'lone Fe'} on another Fe. "
            "Re-derive it (tools/fes_mcpb/).")
    flipped = sorted({c["fe"] for c in model})[pflip[0] - 1]
    if (rn, state) == ("FES", "red") and             {c["fe"] for c in model[:2]} != {flipped}:
        raise StageError(
            f"[separate] {lbl}: in the package {name} the flipped Fe (the "
            f"Fe(II)) is {flipped}, not the Fe of the 1st and 2nd Cys of the "
            f"derivation ({model[0]['resseq']}, {model[1]['resseq']}), which "
            "is the Fe(II) of the reduced plant-type ferredoxin (Dugad et al. "
            "1990, doi:10.1021/bi00461a009; F304). Re-derive it.")
    LOG.info("separate: %s -> BONDED %s(Cys)%d site, state %s (%s, S = %s; "
             "package %s). Fe-S rmsd of the crystal against the model %.3f A; "
             "Fe-SG: %s.", lbl, st["cluster"], len(ligands), state,
             st["cluster"], st["S"], name, rmsd,
             ", ".join(f"{x['metal_atom']}-{x['resseq']} {x['dist']:.2f} "
                       f"(model {x['r0']:.2f})" for x in ligands))
    LOG.warning("separate: %s is built with parameters derived on ANOTHER "
                "protein (%s) with MCPB.py + Psi4: it is a "
                "transfer, like ZAFF and the Fe4S4. The redox state (%s) is the "
                "one you gave with --fes-state; the crystal does not show it.",
                lbl, "PDB " + deriv, state)
    # F300: the model is asymmetric; each Fe and Cys unit goes to the
    # homologous Cys position (order in sequence or --fes-cys)
    by_fe: dict[str, list] = {}
    for x in ligands:
        by_fe.setdefault(x["metal_atom"], []).append(x)
    LOG.info("separate: %s: Fe and Cys units of the asymmetric model assigned "
             "by the Cys that bind each Fe, in %s order (F300; derivation %s): "
             "%s.", lbl, "--fes-cys" if order is not None else "sequence",
             deriv, "; ".join(
                 f"{fn} <- " + ", ".join(
                     f"{x['chain']}:{x['resseq']}{x['icode']}" for x in
                     sorted(v, key=lambda x: x["cys_derivacion"]))
                 + " (" + ", ".join(f"{x['unidad']} = Cys {x['cys_derivacion']}"
                                    for x in sorted(
                                        v, key=lambda x: x["cys_derivacion"]))
                 + ")" for fn, v in sorted(by_fe.items())))
    # scientific review of F300: sequence order is not homology; the spacing
    # of the Cys against that of the derivation (site.json) is a cheap check
    here = [x["resseq"] for x in sorted(ligands,
                                        key=lambda x: x["cys_derivacion"])]
    gaps = [b - a for a, b in zip(here, here[1:])]
    dgaps = [b["resseq"] - a["resseq"] for a, b in zip(model, model[1:])]
    if gaps != dgaps:
        LOG.warning("separate: %s: the Cys of the cluster (%s, spacing %s) "
                    "are not spaced as in the derivation %s (%s, spacing %s): "
                    "the fold may not be homologous, and the roles of the Fe "
                    "and Cys (F300) were given by %s order, not by homology.%s",
                    lbl, ", ".join(map(str, here)), gaps, deriv,
                    ", ".join(str(c["resseq"]) for c in model), dgaps,
                    "--fes-cys" if order is not None else "sequence",
                    " The source for the Fe(II) (Dugad et al. 1990) covers "
                    "plant-type ferredoxins only." if rn == "FES" else "")
    if state == "red":
        # F260/F304: which Fe takes the extra electron is fixed by the
        # protein; it follows the Cys of the Fe flipped in the derivation
        crystal = next(f.name for f in fes if fe_name[id(f)] == flipped)
        cys = ", ".join(f"{x['chain']}:{x['resseq']}" for x in by_fe[flipped])
        LOG.warning("separate: %s reduced: the flipped Fe of the model (%s; "
                    "Fe(II) in [Fe2S2]+, the lone Fe(III) in [Fe3S4]0), with "
                    "the charges of its Cys, went to the crystal Fe %s, bound "
                    "to %s (the positions of its Cys in the derivation). If "
                    "your protein localises the electron elsewhere, this "
                    "assignment is not that one.", lbl, flipped, crystal, cys)
    for x in ligands:
        x.pop("r0")
        x.pop("cys_derivacion")
    return Site(package=name,
                description=(f"{st['cluster']}(SCys){len(ligands)} bonded, "
                             f"state {state} (S = {st['S']}, MCPB.py + Psi4 "
                             "broken symmetry)"),
                charge=package_charge(name),
                residues=[{"resname": s["unit"], "atoms": atoms}],
                ligands=ligands, consume=[list(_key(res0)) + [rn]])


def _ask_fes_state(res0) -> StageError:
    st = "\n".join(f"    --fes-state {k:<4} {FES_STATES[(res0.resname, k)]['cluster']} "
                   f"(S = {FES_STATES[(res0.resname, k)]['S']})"
                   for k in FES_STATE_NAMES)
    return StageError(
        f"[separate] {res0.resname} {res0.chain}{res0.resseq}: to build the "
        "cluster BONDED its redox state is needed, and the crystal does not "
        "show it:\n" + st + "\n"
        "  (oxidised is the resting state of most ferredoxins; the charges of "
        "the cluster and its Cys differ between the two).\n"
        "  If the cluster does not take part and you accept running without "
        "it: --ignore-het --metal-sites off.")


# --------------------------------------------------------------------------- #
# Zn (ZAFF)                                                                    #
# --------------------------------------------------------------------------- #
def _ligand_class(at, zn) -> str | None:
    rn = at.resname
    if rn in ("CYS", "CYM", "CYX") and at.name == "SG":
        return "C"
    if rn in ("HIS", "HID", "HIE", "HIP"):
        if at.name == "ND1":
            return "HE"
        if at.name == "NE2":
            return "HD"
    if rn in ("ASP", "ASH") and at.name in ("OD1", "OD2"):
        return "D"
    if rn in CRYSTAL_WATER_NAMES and _elem(at) == "O":
        return "W"
    return "?"


#: distance (A) N/O...N/O that counts as a hydrogen bond
H_BOND = 3.5


def _hid_by_hbond(ligs: list, protein: list):
    """Centres 6 and 7: ZAFF parameterised the two HID separately (from 1CA2)
    and the FIRST one (HD4/HD6) is the one that makes a hydrogen bond through
    the BACKBONE with the HIE of the site (ZAFF tutorial). Returns the ligands
    reordered so that this one comes first, plus a sentence with the criterion
    used (or None if it could not be decided: neither or both make it)."""
    hid = [x for x in ligs if x[0] == "HD"]
    hie = [x for x in ligs if x[0] == "HE"]
    if len(hid) != 2 or len(hie) != 1:
        return ligs, None
    h = hie[0][1]
    hie_polar = [a for a in protein if _key(a) == _key(h)
                   and _elem(a) in ("N", "O")]

    def bridge(lig) -> float:
        a = lig[1]
        bb = [x for x in protein if _key(x) == _key(a)
              and x.name in ("N", "O")]
        return min((_d(x, y) for x in bb for y in hie_polar), default=99.0)

    d = [bridge(x) for x in hid]
    bonded_idx = [i for i, v in enumerate(d) if v <= H_BOND]
    if len(bonded_idx) != 1:
        return ligs, None
    first_hid = hid[bonded_idx[0]]
    other_hid = hid[1 - bonded_idx[0]]
    rest = [x for x in ligs if x[0] != "HD"]
    text = (f"the HID {first_hid[1].resname}{first_hid[1].resseq} makes a "
             f"backbone hydrogen bond with the HIE {h.resseq} "
             f"({d[bonded_idx[0]]:.2f} A) -> it is the first unit; the other one "
             f"({other_hid[1].resseq}, {d[1 - bonded_idx[0]]:.2f} A) the second (ZAFF "
             "criterion)")
    return [first_hid, other_hid] + rest, text


def _zaff_site(zn, protein: list, waters: list, zn_water: str | None
               ) -> Site | str:
    """ZAFF site, or a text explaining why it does not apply."""
    cand, doubtful = [], []
    for a in protein + waters:
        e = _elem(a)
        if e not in CUTOFF_ZN:
            continue
        d = _d(a, zn)
        if d <= CUTOFF_ZN[e]:
            cand.append(a)
        elif d <= ZN_WARNING:
            doubtful.append(f"{a.resname}{a.resseq}@{a.name} at {d:.2f} A")
    if doubtful:
        LOG.warning("separate: Zn %s%d: these are LEFT OUT of the first shell "
                    "(cutoff N/O %.1f A, S %.1f A): %s.", zn.chain, zn.resseq,
                    CUTOFF_ZN["O"], CUTOFF_ZN["S"], "; ".join(doubtful))
    by_res: dict[tuple, list] = {}
    for a in cand:
        by_res.setdefault(_key(a) + (a.resname,), []).append(a)
    ligs = []
    for k, ats in by_res.items():
        classes = {_ligand_class(a, zn) for a in ats}
        if len(ats) > 1:
            return (f"{k[3]} {k[0]}{k[1]}{k[2]} coordinates with {len(ats)} "
                    "atoms (bidentate): ZAFF is for monodentate ligands")
        c = classes.pop()
        if c in (None, "?"):
            return (f"{ats[0].resname} {k[0]}{k[1]}@{ats[0].name} coordinates, "
                    "and it is in no ZAFF centre")
        ligs.append((c, ats[0]))
    comp = tuple(sorted(c for c, _ in ligs))
    if len(ligs) != 4:
        return (f"it is coordinated by {len(ligs)} ligand(s) "
                f"({', '.join(comp) or 'none'}); ZAFF is only for "
                "four-coordinate Zn")
    if comp == WATER_COMPOSITION:
        if not zn_water:
            raise StageError(
                "[separate] Zn with 3 His + 1 water (carbonic anhydrase type): "
                "ZAFF has two centres and the crystal does not say which.\n"
                "  --zn-water h2o  -> neutral water (centre 6)\n"
                "  --zn-water oh   -> hydroxide (centre 7; the active form of "
                "the anhydrase at pH ~7)\n"
                "  or --keep-ions for the non-bonded model.")
        centre = ZAFF_WATER_CENTRES[zn_water]
    elif comp in ZAFF_CENTRES:
        centre = ZAFF_CENTRES[comp]
    else:
        return f"the composition {'/'.join(comp)} is no ZAFF centre"
    cid, zn_unit, units = centre
    # sequence order within each class (decides HD4/HD5, HD8/HD9)
    ligs.sort(key=lambda x: (x[1].chain, x[1].resseq, x[1].icode or ""))
    hid_criterion = None
    if cid in (6, 7):
        ligs, hid_criterion = _hid_by_hbond(ligs, protein)
    remaining = {c: list(us) for c, us in units.items()}
    residues = [{"resname": zn_unit,
                 "atoms": [{"name": "ZN", "element": "ZN", "x": zn.x,
                            "y": zn.y, "z": zn.z}]}]
    ligands, consume = [], [list(_key(zn)) + [zn.resname]]
    for c, a in ligs:
        unit = remaining[c].pop(0)
        if c == "W":
            residues.append({"resname": unit,
                             "atoms": [{"name": "O", "element": "O", "x": a.x,
                                        "y": a.y, "z": a.z}]})
            ligands.append({"clase": "W", "unidad": unit, "atom": "O",
                             "residuo_extra": len(residues) - 1,
                             "metal_residuo": 0, "metal_atom": "ZN",
                             "dist": round(_d(a, zn), 3)})
            consume.append(list(_key(a)) + [a.resname])
            continue
        ligands.append({"chain": a.chain, "resseq": a.resseq,
                         "icode": (a.icode or "").strip(),
                         "resname_cristal": a.resname, "clase": c,
                         "unidad": unit, "atom": a.name,
                         "metal_residuo": 0, "metal_atom": "ZN",
                         "dist": round(_d(a, zn), 3)})
    charge = {1: -2, 2: -1, 3: -1, 4: 0, 5: 1, 6: 2, 7: 1, 8: 0, 9: 1,
             10: 2}[cid]
    label = ", ".join(f"{l['unidad']}"
                         + (f" {l['chain']}{l['resseq']}{l['icode']}"
                            if "chain" in l else "")
                         for l in ligands)
    LOG.info("separate: Zn %s%d -> BONDED ZAFF site, centre %d (%s; %s)",
             zn.chain, zn.resseq, cid, "/".join(comp), label)
    if hid_criterion:
        LOG.info("separate: ZAFF centre %d: %s", cid, hid_criterion)
    elif cid in (6, 7, 9):
        LOG.warning("separate: ZAFF centre %d tells the two HID apart and "
                    "there is no clear structural criterion: they were "
                    "assigned by sequence order. Check it if it matters.", cid)
    # the word 'centro' stays in Spanish: methods.py builds the English report
    # with centros.replace("centro", "centre") over this very text
    return Site(package="zaff",
                 description=f"Zn ZAFF centre {cid} ({'/'.join(comp)})",
                 charge=charge, residues=residues, ligands=ligands,
                 consume=consume)


# --------------------------------------------------------------------------- #
# Heme b (HEM)                                                                 #
# --------------------------------------------------------------------------- #
#: Heme Fe states that can be declared (--heme-state): formal charge of the Fe
#: and spin multiplicity (2S+1). The crystal shows NEITHER of the two (X-ray
#: photoreduction can even change it): it is always asked for.
HEME_STATES = {
    "fe3-hs": (3, 6, "Fe(III) high spin (S = 5/2)"),
    "fe3-ls": (3, 2, "Fe(III) low spin (S = 1/2)"),
    "fe2-hs": (2, 5, "Fe(II) high spin (S = 2)"),
    "fe2-ls": (2, 1, "Fe(II) low spin (S = 0)"),
}
#: CCD codes of the hemes. Only HEM (protoporphyrin IX with Fe, with no covalent
#: bonds to the protein) has an automatic route.
HEME_B = "HEM"
OTHER_HEMES = {"HEC": "heme c (joined to the protein by two thioethers with "
                      "Cys)",
               "HEA": "heme a", "HEB": "heme b (code HEB)",
               "HEO": "heme o", "HDD": "heme d", "SRM": "siroheme"}
#: atoms that coordinate the Fe along the axis: (resname, atom) -> class
AXIAL_CLASS = {("CYS", "SG"): "C", ("CYM", "SG"): "C",
               ("HIS", "NE2"): "HD", ("HID", "NE2"): "HD", ("HIE", "NE2"): "HD",
               ("HIS", "ND1"): "HE", ("HID", "ND1"): "HE", ("HIE", "ND1"): "HE",
               ("MET", "SD"): "M"}
CLASS_NAME = {"C": "Cys (thiolate)", "HD": "His by NE2", "HE": "His by ND1",
                "M": "Met by SD", "W": "water"}
#: (sorted axial ligands, state) -> published package. Whatever is not here is
#: NOT built with a package: it aborts with the ways out (or goes to MCPB.py).
PUBLISHED_HEMES = {(("C",), "fe3-hs"): "hemo-cys-4zf6"}
#: porphyrin atoms that coordinate the Fe
PORPHYRIN_N = ("NA", "NB", "NC", "ND")


def _mol2_atoms(path: Path) -> list[tuple[str, str]]:
    """[(name, type)] of a .mol2."""
    out, inside = [], False
    for l in path.read_text().splitlines():
        if l.startswith("@<TRIPOS>"):
            inside = l.strip() == "@<TRIPOS>ATOM"
            continue
        p = l.split()
        if inside and len(p) >= 6:
            out.append((p[1], p[5]))
    return out


def _metal_r0(pq: dict) -> dict[str, float]:
    """r0 (A) of each bond of the package Fe, by the name of the coordinating
    atom ({'SG': 2.3197, 'NA': 2.0761...}), read from the frcmod and the
    mol2."""
    base = METAL_DIR / pq["dir"]
    type_of = {}
    for u, f in pq["mol2"]:
        if u in pq.get("aminoacidos", []) or u.startswith("HM"):
            type_of.update(dict(_mol2_atoms(base / f)))
    r0, sec = {}, None
    for l in (base / pq["frcmod"][0]).read_text().splitlines():
        s = l.strip()
        if s in ("BOND", "ANGLE", "ANGL"):
            sec = s
            continue
        if sec == "BOND" and re.match(r"^\S{1,2}\s?-\S{1,2}\s", l):
            a, b = (x.strip() for x in l[:5].split("-"))
            partner = b if a == "M1" else a if b == "M1" else None
            if partner:
                for name, t in type_of.items():
                    if t == partner:
                        r0[name] = float(l[5:].split()[1])
    return r0


def package_charge(name: str) -> int:
    """Charge of the site = sum of the charges of the package .mol2 units (it
    is read, not written by hand). Aborts if it is not an integer."""
    pq = PACKAGES[name]
    total = 0.0
    for _, f in pq.get("mol2", []):
        inside = False
        for l in (METAL_DIR / pq["dir"] / f).read_text().splitlines():
            if l.startswith("@<TRIPOS>"):
                inside = l.strip() == "@<TRIPOS>ATOM"
                continue
            p = l.split()
            if inside and len(p) >= 9:
                total += float(p[8])
    if abs(total - round(total)) > 1e-3:
        raise StageError(f"[separate] the package {name} adds up to "
                         f"{total:.4f} e: that is not an integer charge.")
    return int(round(total))


def _ask_heme_state(res0, axes: str) -> StageError:
    options = "\n".join(f"    --heme-state {k:<7} {v[2]}"
                         for k, v in HEME_STATES.items())
    published = "; ".join(
        f"{'/'.join(CLASS_NAME[c] for c in comp)} + {hstate}"
        for (comp, hstate) in PUBLISHED_HEMES)
    return StageError(
        f"[separate] heme {res0.resname} {res0.chain}{res0.resseq}: axis "
        f"{axes}. To build it BONDED the state of the Fe is needed, and the "
        "crystal does not show it:\n" + options + "\n"
        f"  With published parameters today: {published}.\n"
        "  Any other combination needs --metal-sites mcpb (MCPB.py + "
        "Psi4) or 'molechestra mcpb' with a hand-written input.\n"
        "  If the heme does not take part and you accept running without it: "
        "--ignore-het --metal-sites off.")


def _heme_site(res_atoms: list, protein: list, waters: list, other_het: list,
               state: str | None, mcpb: bool) -> Site | dict:
    """Bonded site of a heme b. Returns the Site of the published package, or a
    dict with the description of the site for MCPB.py (if `mcpb`). If there is
    no route, it ABORTS with an explanation: a heme is never discarded in
    silence."""
    res0 = res_atoms[0]
    lbl = f"{res0.resname} {res0.chain}{res0.resseq}"
    fes = [a for a in res_atoms if _elem(a) == "FE"]
    if len(fes) != 1:
        raise StageError(f"[separate] the heme {lbl} has {len(fes)} Fe atoms "
                         "(1 was expected).")
    fe = fes[0]
    names = {a.name for a in res_atoms}
    missing_n = [n for n in PORPHYRIN_N if n not in names]
    if missing_n:
        raise StageError(f"[separate] the heme {lbl} does not have the "
                         f"porphyrin N {missing_n}: the site cannot be built.")
    cutoffs = generic_cutoff("FE")
    far = [f"{a.name} {_d(a, fe):.2f} A" for a in res_atoms
             if a.name in PORPHYRIN_N and _d(a, fe) > cutoffs["N"]]
    if far:
        raise StageError(f"[separate] in the heme {lbl} the Fe is not bound to "
                         f"the porphyrin ({', '.join(far)}; cutoff "
                         f"{cutoffs['N']} A).")
    # axis: protein, waters and any other HETATM (ligand, O2, CO, CN-...)
    # Any heavy atom of a non-water HETATM at <= the MCPB cut_off is a ligand on
    # the Fe, whatever its element: a CO or a CN- bind through the C
    # (scientific review 2026-11-13: they used to pass without aborting).
    for a in other_het:
        if _elem(a) == "H" or a.resname in CRYSTAL_WATER_NAMES:
            continue
        if _d(a, fe) <= CUTOFF_MCPB:
            raise StageError(
                f"[separate] the Fe of the heme {lbl} has a ligand on top of "
                f"it: {a.resname} {a.chain}{a.resseq}@{a.name} at "
                f"{_d(a, fe):.2f} A "
                f"(cutoff {CUTOFF_MCPB} A, the cut_off of MCPB.py). A ligand "
                "on the iron (O2, CO, CN-, the substrate...) is NOT built "
                "automatically: the model has to include it in the QM.\n"
                "  Use 'molechestra mcpb' with a hand-written input, or remove "
                "that ligand from the structure if you want the form without "
                "it.")
    axes, doubtful = [], []
    for a in protein + waters + other_het:
        e = _elem(a)
        if e not in cutoffs:
            continue
        d = _d(a, fe)
        if d <= cutoffs[e]:
            axes.append(a)
        elif d <= CUTOFF_MCPB:
            doubtful.append(f"{a.resname}{a.resseq}@{a.name} at {d:.2f} A")
    if doubtful:
        LOG.warning("separate: heme %s: these are LEFT OUT of the axis "
                    "(Harding 2006 cutoffs: N/O %.1f A, S %.1f A) %s.", lbl,
                    cutoffs["O"], cutoffs["S"], "; ".join(doubtful))
    classes, ligs = [], []
    for a in axes:
        if a.resname in CRYSTAL_WATER_NAMES:
            c = "W"
        else:
            c = AXIAL_CLASS.get((a.resname, a.name))
        if c is None or (a.record == "HETATM" and c != "W"
                         and a.resname not in ("CYS", "HIS", "MET")):
            raise StageError(
                f"[separate] the Fe of the heme {lbl} is coordinated by "
                f"{a.resname} {a.chain}{a.resseq}@{a.name} ({_d(a, fe):.2f} A). "
                "A ligand (O2, CO, CN-, the substrate...) or a residue that is "
                "not Cys/His/Met (e.g. the Tyr phenolate of the catalases) on "
                "the iron is NOT built automatically: the "
                "model has to include it in the QM.\n"
                "  Use 'molechestra mcpb' with a hand-written input, or remove that "
                "ligand from the structure if what you want is the form "
                "without it.")
        classes.append(c)
        ligs.append((c, a))
    if len(ligs) > 2:
        raise StageError(f"[separate] the Fe of the heme {lbl} has {len(ligs)} "
                         "axial ligands (2 at most): check the structure.")
    comp = tuple(sorted(classes))
    axes_txt = (" + ".join(f"{CLASS_NAME[c]} ({a.resname}{a.resseq}@{a.name} "
                           f"{_d(a, fe):.2f} A)" for c, a in ligs)
                or "no axial ligands")
    if state is None:
        raise _ask_heme_state(res0, axes_txt)
    if state not in HEME_STATES:
        raise StageError(f"[separate] --heme-state '{state}' does not exist: "
                         f"{', '.join(HEME_STATES)}.")
    pq_name = PUBLISHED_HEMES.get((comp, state))
    if pq_name is None:
        if mcpb:
            return {"fe": fe, "ligs": ligs, "estado": state, "comp": comp,
                    "ejes_txt": axes_txt}
        raise StageError(
            f"[separate] heme {lbl}: axis {axes_txt}, "
            f"{HEME_STATES[state][2]}. "
            "That combination has NO parameter package in molechestra "
            f"(there are: {', '.join(f'{c} + {e}' for c, e in PUBLISHED_HEMES)})"
            ".\n"
            "  * --metal-sites mcpb: MCPB.py + Psi4 builds it (hours of QM; it "
            "stays in the library)\n"
            "  * 'molechestra mcpb' with a hand-written input\n"
            "  * --ignore-het --metal-sites off if the heme does not take part "
            "and you accept running without it.")
    if doubtful:
        # the package is FIVE-coordinate: a donor up to the MCPB cut_off
        # (2.8 A, the tutorial one) can be a sixth ligand, and that is not
        # decided by the first-shell cutoff (2.5 A for Fe, Harding 2006),
        # which is "an arbitrary definition" in the paper itself
        raise StageError(
            f"[separate] heme {lbl}: the package {pq_name} is for the "
            f"FIVE-coordinate Fe and there are donors closer than "
            f"{CUTOFF_MCPB} A to the Fe "
            f"(the cut_off of MCPB.py) outside the axis: {'; '.join(doubtful)}."
            "\n"
            "  If it is a sixth ligand: --metal-sites mcpb with the matching "
            "--heme-state.\n"
            "  If it is not: 'molechestra mcpb' with a hand-written input.")
    pq = PACKAGES[pq_name]
    base = METAL_DIR / pq["dir"]
    # the heme names of the package (without the Fe, which goes in its own unit)
    u_heme, f_heme = next((u, f) for u, f in pq["mol2"] if u.startswith("HM"))
    u_fe = next(u for u, f in pq["mol2"] if u.startswith("FE"))
    u_cys = pq["aminoacidos"][0]
    template = {n for n, _ in _mol2_atoms(base / f_heme)
                 if not n.startswith("H")}
    heavy = [a for a in res_atoms if a is not fe and _elem(a) != "H"]
    unknown = sorted(a.name for a in heavy if a.name not in template)
    if unknown:
        raise StageError(f"[separate] the heme {lbl} has atoms the unit "
                         f"{u_heme} does not know: {unknown}. Is it another heme "
                         "under the HEM code?")
    missing = sorted(template - {a.name for a in heavy})
    if missing:
        LOG.warning("separate: the heme %s is missing %d heavy atom(s) in the "
                    "crystal (%s): tleap builds them from the %s template.",
                    lbl, len(missing), ", ".join(missing), u_heme)
    r0 = _metal_r0(pq)
    ligands = []
    for c, a in ligs:
        ligands.append({"chain": a.chain, "resseq": a.resseq,
                         "icode": (a.icode or "").strip(),
                         "resname_cristal": a.resname, "clase": c,
                         "unidad": u_cys, "atom": a.name,
                         "metal_residuo": 0, "metal_atom": "FE",
                         "dist": round(_d(a, fe), 3)})
    for a in res_atoms:
        if a.name in PORPHYRIN_N:
            ligands.append({"clase": "P", "unidad": u_heme, "atom": a.name,
                             "residuo_extra": 1, "metal_residuo": 0,
                             "metal_atom": "FE", "dist": round(_d(a, fe), 3)})
    diff = ", ".join(f"Fe-{l['atom']} {l['dist']:.2f} (model {r0[l['atom']]:.2f})"
                    for l in ligands if l["atom"] in r0)
    LOG.info("separate: %s -> BONDED heme site (package %s: %s, axis %s). "
             "Crystal distances against the model equilibrium, in A: %s.",
             lbl, pq_name, HEME_STATES[state][2], axes_txt, diff)
    LOG.warning("separate: the heme %s is built with the parameters of ANOTHER "
                "protein (P450 4ZF6, MCPB.py tutorial): it is a "
                "transfer, like ZAFF. 'methods' declares it.", lbl)
    residues = [
        {"resname": u_fe, "atoms": [{"name": "FE", "element": "FE",
                                     "x": fe.x, "y": fe.y, "z": fe.z}]},
        {"resname": u_heme, "atoms": [
            {"name": a.name, "element": _elem(a), "x": a.x, "y": a.y,
             "z": a.z} for a in heavy]}]
    return Site(package=pq_name,
                 description=(f"heme b {HEME_STATES[state][2]}, axis "
                              f"{'/'.join(CLASS_NAME[c] for c in comp)}"),
                 charge=package_charge(pq_name), residues=residues,
                 ligands=ligands, consume=[list(_key(res0)) + [res0.resname]])


#: charge of the organic part of heme b without the Fe: protoporphyrin IX
#: deprotonated at the four N (2-) and the two propionates (2-) at pH ~7. It is
#: the one the official MCPB.py tutorial uses for the heme (antechamber -nc -4).
HEM_CHARGE_WITHOUT_FE = -4
#: charge of each axial ligand in the state 'protonate' forces
AXIAL_CHARGE = {"C": -1, "HD": 0, "HE": 0, "M": 0, "W": 0}


def mcpb_heme_site(res_atoms: list, h: dict) -> Site:
    """Heme with no published package -> site for MCPB.py + Psi4 (in 'param').

    The Fe goes in as an ion (charge and multiplicity from --heme-state), the
    porphyrin as a non-standard residue ('naa': 'param' builds its .mol2 with
    antechamber) and the axial ligands as in a monatomic site. An axial water
    goes in NEUTRAL (H2O): a hydroxide is not visible in the crystal and is not
    guessed."""
    fe, ligs, state = h["fe"], h["ligs"], h["estado"]
    q, mult, txt = HEME_STATES[state]
    res0 = res_atoms[0]
    residues = [{"resname": "FE",
                 "atoms": [{"name": "FE", "element": "FE", "x": fe.x,
                            "y": fe.y, "z": fe.z}],
                 "carga_metal": q, "multiplicidad": mult}]
    ligands, consume = [], [list(_key(res0)) + [res0.resname]]
    for c, a in ligs:
        if c == "W":
            residues.append({"resname": "WAT", "atoms": [
                {"name": "O", "element": "O", "x": a.x, "y": a.y, "z": a.z}]})
            consume.append(list(_key(a)) + [a.resname])
            ligands.append({"clase": "W", "unidad": None, "atom": "O",
                             "residuo_extra": len(residues) - 1,
                             "metal_residuo": 0, "metal_atom": "FE",
                             "dist": round(_d(a, fe), 3)})
            continue
        ligands.append({"chain": a.chain, "resseq": a.resseq,
                         "icode": (a.icode or "").strip(),
                         "resname_cristal": a.resname, "clase": c,
                         "unidad": None, "atom": a.name, "metal_residuo": 0,
                         "metal_atom": "FE", "dist": round(_d(a, fe), 3)})
    residues.append({"resname": HEME_B, "naa": "hemo",
                     "carga_naa": HEM_CHARGE_WITHOUT_FE,
                     "atoms": [{"name": a.name, "element": _elem(a), "x": a.x,
                                "y": a.y, "z": a.z} for a in res_atoms
                               if a is not fe and _elem(a) != "H"]})
    ihem = len(residues) - 1
    for a in res_atoms:
        if a.name in PORPHYRIN_N:
            ligands.append({"clase": "P", "unidad": None, "atom": a.name,
                             "residuo_extra": ihem, "metal_residuo": 0,
                             "metal_atom": "FE", "dist": round(_d(a, fe), 3)})
    charge = q + HEM_CHARGE_WITHOUT_FE + sum(AXIAL_CHARGE[c] for c, _ in ligs)
    LOG.info("separate: %s %s%d -> heme for MCPB.py + Psi4: %s, axis %s; site "
             "charge %+d, multiplicity %d.", res0.resname, res0.chain,
             res0.resseq, txt, h["ejes_txt"], charge, mult)
    if any(c == "W" for c, _ in ligs):
        LOG.warning("separate: the axial water of the heme %s%d goes in as "
                    "neutral H2O. If in your state it is a hydroxide (e.g. "
                    "alkaline metmyoglobin), this model does not apply.",
                    res0.chain, res0.resseq)
    return Site(package="mcpb",
                 description=(f"heme b {txt}, axis "
                              + ("/".join(CLASS_NAME[c] for c in h["comp"])
                                 or "free") + " (MCPB.py + Psi4)"),
                 charge=charge, residues=residues, ligands=ligands,
                 consume=consume)


# --------------------------------------------------------------------------- #
# Heme c (HEC)                                                                 #
# --------------------------------------------------------------------------- #
# The heme c is joined to the chain by TWO thioethers: the SG of the two Cys of
# the CXXCH motif replace the leaving H1/H2 that the CCD gives to CAB and CAC.
# There are no published parameters in molechestra for it (bibliography of
# 2026-11-23 in cofactors/published/metal/README.md), so it is built with
# MCPB.py + Psi4 only. The partition is the one F78 verified for the second
# residue of a bicovalent cofactor: the two Cys stay WHOLE in the chain as CYX
# (ff14SB) and the heme unit ends at CAB/CAC; the SG-CAB and SG-CAC bonds are
# declared in tleap with junction terms from parmchk2. In the QM models the
# heme is capped with a link H on CAB/CAC (pointing to the SG), so that the
# MCPB caps of the axial His (built from the residue before it, the Cys of the
# CXXCH) see a complete Cys (scientific review of 2026-11-23: a CB-less stub
# left the ACE with two H and an odd-electron large model).
HEME_C = "HEC"
#: heme atom bound to the SG -> name of its link H in the QM models (removed
#: afterwards, its charge goes to that heme atom)
HEME_C_LINK_H = {"CAB": "HLB", "CAC": "HLC"}
#: charge of the heme c unit WITHOUT the Fe: porphyrin 2- and both propionates
#: 2- (as heme b, HEM_CHARGE_WITHOUT_FE); the link H replace the neutral SG
HEC_CHARGE_WITHOUT_FE = HEM_CHARGE_WITHOUT_FE


def heme_c_thioethers(res_atoms: list, protein: list,
                      covalent: list | None) -> list[dict]:
    """The two Cys of the heme c, from the `_struct_conn` of the mmCIF (never
    from the geometry: a short contact is not a bond, same rule as covalent.py).
    Aborts if they are not exactly CAB-SG and CAC-SG to two Cys."""
    res0 = res_atoms[0]
    lbl = f"{res0.resname} {res0.chain}{res0.resseq}"
    found = {}
    for e in covalent or []:
        for me, other in (("1", "2"), ("2", "1")):
            if (e[f"res{me}"] == HEME_C and e[f"chain{me}"] == res0.chain
                    and int(e[f"num{me}"]) == res0.resseq
                    and e[f"atom{me}"] in HEME_C_LINK_H):
                found.setdefault(e[f"atom{me}"], []).append(
                    {"chain": e[f"chain{other}"], "resseq": int(e[f"num{other}"]),
                     "resname": e[f"res{other}"], "atom": e[f"atom{other}"]})
    if not covalent:
        raise StageError(
            f"[separate] heme c {lbl}: the two thioethers with the Cys of the "
            "CXXCH motif are read from the `_struct_conn` of the mmCIF (molechestra "
            "does not infer covalent bonds from the geometry) and this input "
            "has none. Use the mmCIF of the entry (rcsb.org, <code>.cif).")
    bad = [f"{k}: {v}" for k, v in found.items()
           if len(v) != 1 or v[0]["resname"] not in ("CYS", "CYX", "CYM")
           or v[0]["atom"] != "SG"]
    missing = [k for k in HEME_C_LINK_H if k not in found]
    if bad or missing:
        raise StageError(
            f"[separate] heme c {lbl}: a heme c is bound through CAB-SG and "
            "CAC-SG to two Cys, and the `_struct_conn` of this file says "
            f"otherwise ({'; '.join(bad) or 'missing: ' + ', '.join(missing)}). "
            "It is not built: check the structure, or 'molechestra mcpb' with a "
            "hand-written input.")
    out = []
    for heme_atom, (partner,) in found.items():
        cys = [a for a in protein if a.chain == partner["chain"]
               and a.resseq == partner["resseq"]]
        if len({(a.icode or "").strip() for a in cys}) > 1:
            # _struct_conn (auth numbering) does not carry the insertion code
            raise StageError(
                f"[separate] heme c {lbl}: {partner['chain']}"
                f"{partner['resseq']} has insertion codes and the "
                "`_struct_conn` does not say which one makes the thioether. "
                "Use 'molechestra mcpb' with a hand-written input.")
        names = {a.name: a for a in cys}
        if not all(n in names for n in ("N", "CA", "C", "CB", "SG")):
            raise StageError(
                f"[separate] heme c {lbl}: the Cys {partner['chain']}"
                f"{partner['resseq']} of the thioether with {heme_atom} is "
                "incomplete in the structure (N, CA, C, CB and SG are needed).")
        out.append({"chain": partner["chain"], "resseq": partner["resseq"],
                    "icode": (cys[0].icode or "").strip(),
                    "resname_cristal": cys[0].resname, "heme_atom": heme_atom,
                    "cb": names["CB"], "sg": names["SG"],
                    "dist": round(_d(names["SG"], next(
                        a for a in res_atoms if a.name == heme_atom)), 3)})
    return sorted(out, key=lambda t: t["heme_atom"])


def heme_c_site(res_atoms: list, protein: list, waters: list,
                other_het: list, state: str | None, mcpb: bool,
                covalent: list | None) -> dict:
    """Heme c -> description of the site for MCPB.py (the only route). It
    aborts, with the ways out, when the route is not asked for."""
    res0 = res_atoms[0]
    lbl = f"{res0.resname} {res0.chain}{res0.resseq}"
    thio = heme_c_thioethers(res_atoms, protein, covalent)
    if not mcpb:
        raise StageError(
            f"[separate] heme c {lbl} (thioethers with "
            + ", ".join(f"Cys{t['resseq']}@SG-{t['heme_atom']}" for t in thio)
            + "): molechestra ships NO parameter package for the heme c (see "
            "cofactors/published/metal/README.md). It is built with MCPB.py + "
            "Psi4:\n  --metal-sites mcpb --heme-state <state> (hours of QM; "
            "it stays in the library)\n  or, if the heme does not take part "
            "and you accept running without it: --ignore-het --metal-sites "
            "off.")
    # the axis, the state and the ligands on the Fe: the same rules as heme b
    h = _heme_site(res_atoms, protein, waters, other_het, state, mcpb=True)
    if not isinstance(h, dict):
        raise StageError(
            f"[separate] heme c {lbl}: the axis matches the published package "
            f"of a heme b ({h.package}), which does not apply to a heme c. "
            "Use 'molechestra mcpb' with a hand-written input.")
    if not all(c in ("HD", "HE", "M") for c in h["comp"]) or not h["comp"]:
        LOG.warning("separate: heme c %s with axis %s: the usual ones are "
                    "His/Met (cytochrome c) and His/His (multiheme "
                    "cytochromes).", lbl, h["ejes_txt"])
    return dict(h, tioeteres=thio)


def mcpb_heme_c_site(res_atoms: list, h: dict) -> Site:
    """Heme c -> site for MCPB.py + Psi4. As `mcpb_heme_site`; the two Cys of
    the thioethers go in as 'T' ligands only so that 'protonate' leaves them as
    CYX (no HG): they are NOT bonds to the Fe. `tioeteres` of the heme residue
    keeps, per thioether, the Cys, the heme atom and the SG position (where
    the link H of the QM models points)."""
    s = mcpb_heme_site(res_atoms, h)
    heme = next(r for r in s.residues if r["resname"] == HEME_B)
    heme["resname"] = HEME_C
    heme["naa"] = "hemo_c"
    heme["carga_naa"] = HEC_CHARGE_WITHOUT_FE
    arms = []
    for t in h["tioeteres"]:
        arms.append({"chain": t["chain"], "resseq": t["resseq"],
                     "icode": t["icode"], "heme_atom": t["heme_atom"],
                     "link_h": HEME_C_LINK_H[t["heme_atom"]],
                     "sg_xyz": [t["sg"].x, t["sg"].y, t["sg"].z]})
        s.ligands.append({"chain": t["chain"], "resseq": t["resseq"],
                          "icode": t["icode"],
                          "resname_cristal": t["resname_cristal"],
                          "clase": "T", "unidad": None, "atom": "SG",
                          "metal_residuo": 0, "metal_atom": None,
                          "dist": t["dist"]})
    heme["tioeteres"] = arms
    txt = HEME_STATES[h["estado"]][2]
    s.description = ("heme c " + txt + ", axis "
                     + ("/".join(CLASS_NAME[c] for c in h["comp"]) or "free")
                     + ", thioethers " + "/".join(
                         f"Cys{t['resseq']}" for t in h["tioeteres"])
                     + " (MCPB.py + Psi4)")
    LOG.info("separate: %s %s%d -> heme c for MCPB.py + Psi4: thioethers with "
             "%s (whole Cys, CYX; the SG-heme bonds are declared in tleap).",
             res_atoms[0].resname, res_atoms[0].chain, res_atoms[0].resseq,
             ", ".join(f"Cys{t['resseq']}" for t in h["tioeteres"]))
    return s


# --------------------------------------------------------------------------- #
# API for the stages                                                           #
# --------------------------------------------------------------------------- #
@dataclass
class _Detector:
    """F410: what `detect` decides, in one place.

    `detect` was a single function with complexity 78, **15 parameters** and 9
    levels of nesting: the worst in the package. The 15 parameters are what the
    console asked for and they travel together through every decision; here
    they are fields, and what is being accumulated (the sites, the warnings and
    what is left pending) are fields too, so each kind of site is one method
    that returns its `Site` or `None`.

    A `None` means "this residue does NOT become a bonded site", and the reason
    is already in `warnings`: that is exactly what the `continue` of the old
    loop meant.
    """

    protein: list
    waters: list
    het: dict
    keep_ions: bool
    zn_water: str | None
    chains: set | None = None
    mcpb: bool = False
    charges: dict | None = None
    spins: dict | None = None
    exclude: set | None = None
    mcpb_elements: set | None = None
    heme_state: str | None = None
    ignore_het: bool = False
    fes_state: str | None = None
    covalent: list | None = None
    exclude_keys: set | None = None
    fes_cys: list | None = None

    sites: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    pending_mcpb: list = field(default_factory=list)
    pending_heme: list = field(default_factory=list)
    fes_cys_used: set = field(default_factory=set)

    # --- what the console decided ------------------------------------------ #
    def to_mcpb(self, at) -> bool:
        """Is this metal built by MCPB? With --mcpb-metals, only the listed ones
        (and those go to MCPB even with --keep-ions: that is the way to have the
        Zn bonded and the Ca non-bonded). Without the list, all of them unless
        --keep-ions asks for the non-bonded one."""
        if not self.mcpb or _elem(at) not in MCPB_METALS:
            return False
        if self.mcpb_elements:
            return _elem(at) in self.mcpb_elements
        return not self.keep_ions

    def _other_het(self, k) -> list:
        """The atoms of the OTHER HETATM residues (not the waters): what a heme
        looks at to decide whether something of the crystal coordinates it."""
        return [a for kk, aa in self.het.items() if kk != k
                and kk[3] not in CRYSTAL_WATER_NAMES for a in aa]

    # --- one method per kind of site --------------------------------------- #
    def _heme_b(self, k, ats):
        chains, warnings = self.chains, self.warnings
        if chains and k[0] not in chains:
            return None
        if self.heme_state is None and self.ignore_het:
            warnings.append(f"HEM {k[0]}{k[1]}: without --heme-state the "
                            "bonded site is not built (--ignore-het)")
            return None
        s = _heme_site(ats, self.protein, self.waters, self._other_het(k),
                       self.heme_state, self.mcpb)
        if isinstance(s, dict):
            self.pending_heme.append((ats, s))
            return None
        return s

    def _heme_c(self, k, ats):
        chains, warnings = self.chains, self.warnings
        if chains and k[0] not in chains:
            return None
        if self.heme_state is None and self.ignore_het:
            warnings.append(f"HEC {k[0]}{k[1]}: without --heme-state the "
                            "bonded site is not built (--ignore-het)")
            return None
        h = heme_c_site(ats, self.protein, self.waters, self._other_het(k),
                        self.heme_state, self.mcpb, self.covalent)
        self.pending_heme.append((ats, h))
        return None

    def _fe4s4(self, k, ats):
        s = _fe4s4_site(ats, self.protein)
        if s is None:
            self.warnings.append(
                f"SF4 {k[0]}{k[1]}: it is not bound to 4 Cys (one "
                "per Fe); the Fe4S4(Cys)4 package does not apply")
        return s

    def _fes(self, k, ats):
        """F260: FES (Fe2S2) and F3S (Fe3S4). Their state is NOT visible in the
        crystal, so without --fes-state it aborts asking for it."""
        rn, fes_state = k[3], self.fes_state
        if self.chains and k[0] not in self.chains:
            return None
        if fes_state is None:
            if self.ignore_het:
                self.warnings.append(f"{rn} {k[0]}{k[1]}: without --fes-state "
                                     "the bonded site is not built "
                                     "(--ignore-het)")
                return None
            raise _ask_fes_state(ats[0])
        if fes_state not in FES_STATE_NAMES:
            raise StageError(f"[separate] --fes-state '{fes_state}' does "
                             f"not exist: {', '.join(FES_STATE_NAMES)}.")
        if FES_PACKAGES[(rn, fes_state)] not in PACKAGES:
            raise StageError(
                f"[separate] {rn} {k[0]}{k[1]}: the package "
                f"{FES_PACKAGES[(rn, fes_state)]} is not in "
                f"{METAL_DIR} (its derivation, tools/fes_mcpb/, has not "
                "been harvested). Use 'molechestra mcpb' with a hand-written "
                "input, or --ignore-het --metal-sites off.")
        s = _fes_site(ats, self.protein, fes_state, self.fes_cys,
                      self.fes_cys_used)
        if s is None:
            n = FES_STATES[(rn, fes_state)]["n_cys"]
            self.warnings.append(f"{rn} {k[0]}{k[1]}: it is not bound to {n} "
                                 "Cys as the model; the derived package does "
                                 "not apply")
        return s

    def _zn(self, k, ats):
        if self.keep_ions and not self.to_mcpb(ats[0]):
            return None
        s = _zaff_site(ats[0], self.protein, self.waters, self.zn_water)
        if isinstance(s, str):
            if self.to_mcpb(ats[0]):
                self.pending_mcpb.append(ats[0])
                return None
            self.warnings.append(f"ZN {k[0]}{k[1]}: {s}")
            return None
        return s

    # --- the dispatch ------------------------------------------------------ #
    def site_for(self, k, ats):
        """The bonded site of ONE HETATM residue, or None if it does not become
        one (the reason, if there is one to give, is already in `warnings`)."""
        rn = k[3]
        if self.exclude and rn in self.exclude:
            return None
        if self.exclude_keys and k in self.exclude_keys:
            return None                 # a site with the user's parameters
        if rn == HEME_B:
            return self._heme_b(k, ats)
        if rn == HEME_C:
            return self._heme_c(k, ats)
        if rn in OTHER_HEMES:
            self.warnings.append(f"{rn} {k[0]}{k[1]}: {OTHER_HEMES[rn]}; molechestra "
                                 "builds only heme b (HEM). For this one you "
                                 "need 'molechestra mcpb' with a hand-written input")
            return None
        if rn == "SF4":
            return self._fe4s4(k, ats)
        if rn in ("FES", "F3S"):
            return self._fes(k, ats)
        if rn == "ZN" and len(ats) == 1:
            return self._zn(k, ats)
        if len(ats) == 1 and self.to_mcpb(ats[0]):
            self.pending_mcpb.append(ats[0])
            return None
        return None

    def _discarded_chain(self, s) -> bool:
        """Is the site coordinated by a residue of a chain --chains leaves out?
        Building it would put a bond to a residue that is not in the system."""
        return bool([l for l in s.ligands if "chain" in l and self.chains
                     and l["chain"] not in self.chains])

    # --- the three passes --------------------------------------------------- #
    def collect(self) -> None:
        """First pass: one site per HETATM residue of the crystal."""
        for k, ats in self.het.items():
            s = self.site_for(k, ats)
            if s is None:
                continue
            if self._discarded_chain(s):
                self.warnings.append(
                    f"{k[3]} {k[0]}{k[1]}: it is coordinated by a residue "
                    "of a chain that --chains discards")
                continue
            self.sites.append(s)

    def check_fes_cys(self) -> None:
        """Scientific review of F300: an explicit order (--fes-cys) that matched
        no cluster must not fall back to the sequence order in silence."""
        unused = [o for i, o in enumerate(self.fes_cys or [])
                  if i not in self.fes_cys_used]
        if unused:
            raise StageError(
                "[separate] --fes-cys "
                + "; ".join(",".join(f"{ch}:{n}" for ch, n in o)
                            for o in unused)
                + ": none of those Cys is bound to an FES/F3S built here "
                "(wrong chain or number, or no --fes-state). Check the Cys "
                "listed in the log of separate.")

    def resolve_pending(self) -> None:
        """Second pass: the hemes and the metals that go to MCPB.py, which can
        only be resolved once every residue has been looked at."""
        for ats, h in self.pending_heme:
            s = (mcpb_heme_c_site(ats, h) if "tioeteres" in h
                 else mcpb_heme_site(ats, h))
            # F414: the same check the other two loops make. Without it a heme
            # whose axial ligand or thioether fell in a chain that --chains
            # leaves out was built anyway, declaring a bond to a residue that
            # is not going to be in the system, and in silence.
            if self._discarded_chain(s):
                a = ats[0]
                self.warnings.append(
                    f"{a.resname} {a.chain}{a.resseq}: it is coordinated "
                    "by a residue of a chain that --chains discards")
                continue
            self.sites.append(s)
        missing = []
        for m in self.pending_mcpb:
            el = _elem(m)
            q = (self.charges or {}).get(
                el, DEFAULT_CHARGE_SPIN.get(el, (None,))[0])
            mu = (self.spins or {}).get(
                el, DEFAULT_CHARGE_SPIN.get(el, (None, None))[1])
            if q is None or mu is None:
                missing.append(el)
                continue
            s = mcpb_site(m, self.protein, self.waters, q, mu)
            if self._discarded_chain(s):
                self.warnings.append(
                    f"{m.resname} {m.chain}{m.resseq}: it is coordinated "
                    "by a residue of a chain that --chains discards")
                continue
            self.sites.append(s)
        if missing:
            raise StageError(
                "[separate] to build with MCPB.py the charge and the "
                f"multiplicity of {', '.join(sorted(set(missing)))} are "
                "needed.\n"
                "  The oxidation state and the spin of a transition metal are "
                "not visible in the crystal\n"
                "  (Fe2+/Fe3+, high/low spin; Cu+/Cu2+). Say so with:\n"
                "    --metal-charge FE=2 --metal-spin FE=5   (Fe2+ high spin: "
                "quintet)\n"
                "    --metal-charge CU=2 --metal-spin CU=2   (Cu2+: doublet)")

    def finish(self) -> None:
        """Third pass: what can only be checked with every site in hand, and the
        numbering they take in the complex."""
        with_mol2 = [s.package for s in self.sites
                     if PACKAGES.get(s.package, {}).get("mol2")]
        if with_mol2 and any(s.package == "mcpb" for s in self.sites):
            raise StageError(
                "[separate] this system has one site with the package "
                f"{with_mol2[0]} and another that goes to MCPB.py: the units "
                "MCPB names (HM1, CM1, FE1...) would clash with those of the "
                "package. Use 'molechestra mcpb' with a hand-written input for the "
                "whole system, or --mcpb-metals to leave the other metal out "
                "of MCPB.")
        n = METAL_RESSEQ
        for s in self.sites:
            for r in s.residues:
                r["chain"], r["resseq"], r["icode"] = METAL_CHAIN, n, ""
                n += 1


def detect(everything: list, *, keep_ions: bool, zn_water: str | None,
             chains: set | None = None, mcpb: bool = False,
             charges: dict | None = None, spins: dict | None = None,
             exclude: set | None = None,
             mcpb_elements: set | None = None,
             heme_state: str | None = None, ignore_het: bool = False,
             fes_state: str | None = None, covalent: list | None = None,
             exclude_keys: set | None = None, fes_cys: list | None = None
             ) -> tuple[list[Site], list[str]]:
    """Bonded sites that can be built with the published packages.

    `everything` are the atoms of full.pdb. `cadenas`: those of --chains (a site
    whose ligand falls in a discarded chain is not built). With `keep_ions`, the
    Zn goes through the non-bonded model (the user asked for it) and ZAFF is not
    looked at. With `mcpb`, the MONATOMIC metals with no package are built with
    MCPB.py + Psi4 (they need charge and multiplicity: `cargas`/`espines` per
    element, or the closed-shell default). `excluir`: resnames that are left
    alone (the requested cofactor). `heme_state`: state of the Fe of the heme b
    (--heme-state); without it, a HEM aborts asking for it, except with
    `ignore_het` (it is discarded as before, with a warning).
    Returns (sites, warnings about metals that found NO package).

    F410: the three passes are in `_Detector`, which is also where the 15
    options live instead of being passed from hand to hand."""
    protein = [a for a in everything if a.record == "ATOM"
                or a.resname in ("CYS", "HIS", "ASP")]
    waters = [a for a in everything if a.resname in CRYSTAL_WATER_NAMES]
    het: dict[tuple, list] = {}
    for a in everything:
        if a.record == "HETATM":
            het.setdefault(_key(a) + (a.resname,), []).append(a)

    d = _Detector(
        protein=protein, waters=waters, het=het,
        keep_ions=keep_ions, zn_water=zn_water, chains=chains, mcpb=mcpb,
        charges=charges, spins=spins, exclude=exclude,
        mcpb_elements=mcpb_elements, heme_state=heme_state,
        ignore_het=ignore_het, fes_state=fes_state, covalent=covalent,
        exclude_keys=exclude_keys, fes_cys=fes_cys)
    d.collect()
    d.check_fes_cys()
    d.resolve_pending()
    d.finish()
    return d.sites, d.warnings


def save(path: Path, sites: list[Site]) -> None:
    if sites:
        path.write_text(json.dumps([s.to_dict() for s in sites], indent=1),
                        encoding="utf-8")
    elif path.exists():
        path.unlink()


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def consumed_keys(sites: list) -> set[tuple]:
    """(chain, resseq, icode, resname) of the crystal items the sites use."""
    out = set()
    for s in sites:
        d = s.to_dict() if isinstance(s, Site) else s
        for c in d["consume"]:
            out.add(tuple(c))
    return out


def protein_renames(sites: list[dict]) -> dict[tuple, dict]:
    """{protonate residue key: ligand} of the coordinating residues."""
    out = {}
    for s in sites:
        for l in s["ligandos"]:
            if "chain" not in l:
                continue
            k = ((l["chain"], l["resseq"], l["icode"]) if l["icode"]
                 else (l["chain"], l["resseq"]))
            out[k] = l
    return out


def bonds_of(sites: list[dict]) -> list[dict]:
    """Metal-ligand bonds in the format of bonds.py."""
    out = []
    for s in sites:
        if s.get("paquete") == "mcpb":
            continue                    # MCPB gives the bonds, in 'param'
        res = s["residuos"]
        for l in s["ligandos"]:
            m = res[l["metal_residuo"]]
            a = {"chain": m["chain"], "resseq": m["resseq"], "icode": "",
                 "resname": m["resname"], "atom": l["metal_atom"]}
            if "residuo_extra" in l:
                r = res[l["residuo_extra"]]
                b = {"chain": r["chain"], "resseq": r["resseq"], "icode": "",
                     "resname": r["resname"], "atom": l["atom"]}
            else:
                b = {"chain": l["chain"], "resseq": l["resseq"],
                     "icode": l["icode"], "resname": l["unidad"],
                     "atom": l["atom"]}
            out.append({"a": a, "b": b, "dist": l["dist"],
                        "paquete": s["paquete"]})
    return out


def tleap_lines(sites: list[dict], stage) -> list[str]:
    """addAtomTypes + loadamberprep + loadamberparams of the packages used.
    `stage(path) -> basename` copies each file to the work dir."""
    used = []
    for s in sites:
        if s["paquete"] == "mcpb" or s.get("paquete_externo"):
            continue                    # loaded elsewhere / below
        if s["paquete"] not in used:
            used.append(s["paquete"])
    lines = []
    external = {s["paquete_externo"]["dir"]: s["paquete_externo"]
                for s in sites if s.get("paquete_externo")}
    for name in used + list(external):
        pq = external.get(name) or PACKAGES[name]
        base = METAL_DIR / pq["dir"]
        types = " ".join(f'{{ "{t}" "{e}" "{h}" }}' for t, e, h in pq["tipos"])
        lines.append(f"addAtomTypes {{ {types} }}")
        for f in pq["prep"]:
            lines.append(f"loadamberprep {stage(base / f)}")
        for u, f in pq.get("mol2", []):
            lines.append(f"{u} = loadmol2 {stage(base / f)}")
        for u in pq.get("aminoacidos", []):
            # the MCPB .mol2 has no head/tail: without this loadpdb does not
            # join it to its neighbours (the peptide bond would be undeclared)
            lines += [f"set {u} head {u}.1.N", f"set {u} tail {u}.1.C",
                       f"set {u}.1 connect0 {u}.1.N",
                       f"set {u}.1 connect1 {u}.1.C",
                       f"set {u} restype protein"]
        for f in pq["frcmod"]:
            lines.append(f"loadamberparams {stage(base / f)}")
    return lines
