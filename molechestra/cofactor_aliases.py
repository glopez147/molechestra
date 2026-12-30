"""cofactor_aliases.py - the same cofactor under all of its names.

THE PROBLEM
-----------
A cofactor does not have ONE name. Reduced NADPH appears as `NDP` in the PDB, as
`NADPH` or `TPNH` in the literature, as `NPH` in the Ryde parameters, as
`NADPH_R` in the file a colleague sends you. The molechestra parameter library
indexes cofactors by `<resname>-q<charge>-<ff>-n<atoms>`, so the SAME molecule
under another resname gave a different key and was parameterised from scratch
again (antechamber AM1-BCC over 74 atoms: minutes of sqm, for nothing).

WHAT THIS MODULE DOES
---------------------
A table of species with all their aliases, so that one can:
  1. recognise that 'NADPH', 'NDP', 'TPNH' and 'NPH' are the same thing;
  2. reuse the parameters already in the library even when they are saved under
     another resname, by RENAMING the resname in the .lib/.mol2 (the parameters
     do not depend on the residue name);
  3. really tell apart the species that are easily confused and are NOT
     interchangeable, which is the other half of the problem.

THE CONFUSIONS THAT MATTER (checked against the RCSB CCD)
---------------------------------------------------------
  * NAD (NAD+, oxidised) vs NAI (NADH, reduced): ONE letter of difference in the
    code and 2 hydrogens in the formula. They are the two redox states.
  * NAP (NADP+, oxidised) vs NDP (NADPH, reduced): the same. `NAP` is NOT
    "generic NADP": it is the oxidised one.
  * FAD (oxidised) vs FDA (FADH2, reduced): the code FAD is the oxidised one.
  * **TRAP IN THE PUBLISHED PARAMETERS**: the `FADH-.lib` of Stuchebrukhov
    defines the unit with the name `FAD`, but the molecule is FADH(-) (reduced,
    anionic). And in the Walker set, `NADH.lib` defines the unit `NAD` and
    `NAD+.lib` defines the unit `NDP` - that is, the unit names are swapped with
    respect to the PDB codes. Loading one believing it is the other gives the
    wrong redox state with no error at all.
  * NAD and NAJ have the SAME InChIKey (NAJ is the "acid form" of the same
    compound): they are interchangeable.
  * FAD and FAS share the InChIKey skeleton (VWWQXMAJTJZDQX) and differ only in
    the stereochemical layer (FAS is the arabino analogue). That is why the
    comparison is done with the FULL InChIKey, never with the first 14
    characters.

The `carga_ph7` column is the formal charge at physiological pH that molechestra
deduces from the `_chem_comp_bond` (see ccd.py); it is in the table so that a
warning can be given when the computed charge is not the expected one, not in
order to impose it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

LOG = logging.getLogger("molechestra")


@dataclass(frozen=True)
class Species:
    """A chemical species of cofactor, with every name it goes by."""
    code: str                 #: RCSB CCD code (the canonical name)
    name: str                 #: human name
    formula: str
    inchikey: str
    charge_ph7: int | None       #: expected formal charge at pH ~7
    alias: tuple[str, ...] = ()  #: other names (codes, parameter resnames)
    reactive: str | None = None  #: usual reactive atom
    note: str = ""

    @property
    def names(self) -> tuple[str, ...]:
        return (self.code, self.name) + self.alias


# --------------------------------------------------------------------------- #
# The table                                                                    #
# --------------------------------------------------------------------------- #
# Data taken from the RCSB Chemical Component Dictionary (data.rcsb.org),
# consulted on 2026-09-11. The aliases include synonyms from the CCD itself, the
# unit names of the published parameter sets (see
# cofactors/published/README.md) and the spellings used in practice.
SPECIES: tuple[Species, ...] = (
    # ---------------- nicotinamides ----------------
    Species(
        code="NAI", name="NADH", formula="C21 H29 N7 O14 P2",
        inchikey="BOPGDPNILDQYTO-NNYOXOHSSA-N", charge_ph7=-2,
        alias=("NADH", "NAH", "DPNH", "NAD-reducido", "NADH_reduced",
               "1,4-dihydronicotinamide-adenine-dinucleotide", "NADRED"),
        reactive="C4N",
        note="REDUCED NAD (the one that transfers the hydride). Careful: the "
             "PDB code is NAI, not 'NADH'. In the Ryde parameters the unit is "
             "called NAH; in the Walker ones, NAD (swapped)."),
    Species(
        code="NAD", name="NAD+", formula="C21 H27 N7 O14 P2",
        inchikey="BAWFJGJZGIEFAR-NNYOXOHSSA-N", charge_ph7=-1,
        alias=("NAD+", "NADP-oxidado", "NAJ", "DPN", "Nadide",
               "nicotinamide-adenine-dinucleotide", "codehydrase-I", "NADOX"),
        reactive="C4N",
        note="OXIDISED NAD. NAJ is the same compound (acid form, same "
             "InChIKey). It is NOT interchangeable with NAI/NADH."),
    Species(
        code="NDP", name="NADPH", formula="C21 H30 N7 O17 P3",
        inchikey="ACFIXJIJDZMPPO-NNYOXOHSSA-N", charge_ph7=-4,
        alias=("NADPH", "NPH", "TPNH", "NADPH_reduced", "NADP-reducido",
               "dihydro-nicotinamide-adenine-dinucleotide-phosphate",
               "2'-NADPH", "NPW_no", "NADPRED"),
        reactive="C4N",
        note="REDUCED NADP, the 5G6R case. PDB code = NDP. Charge -4 with the "
             "2'-phosphate deprotonated (pKa 6-7); the protonated -3 variant "
             "exists (unit NP3 in Ryde)."),
    Species(
        code="NAP", name="NADP+", formula="C21 H28 N7 O17 P3",
        inchikey="XJLXINKUBYWONI-NNYOXOHSSA-N", charge_ph7=-3,
        alias=("NADP+", "NADP", "TPN", "NPD", "coenzyme-II",
               "nicotinamide-adenine-dinucleotide-phosphate",
               "2'-monophosphoadenosine-5'-diphosphoribose", "NADPOX"),
        reactive="C4N",
        note="OXIDISED NADP. Plain 'NADP' usually means THIS one. Do not "
             "confuse it with NDP (=NADPH, reduced)."),
    Species(
        code="NAX", name="6-hydroxy-tetrahydro-NAD",
        formula="C21 H31 N7 O15 P2",
        inchikey="IDBZKGQRLBFUFQ-VPHRTNKSSA-N", charge_ph7=-2,
        alias=("NADX",),
        note="tetrahydro analogue; it is NOT NADH."),
    Species(
        code="TXD", name="1,4,5,6-tetrahydro-NAD",
        formula="C21 H31 N7 O14 P2",
        inchikey="GFDCQHGWOHYWLP-BFAIWXBASA-N", charge_ph7=-2,
        note="over-reduced analogue; it is NOT NADH."),
    Species(
        code="TXP", name="1,4,5,6-tetrahydro-NADP",
        formula="C21 H32 N7 O17 P3",
        inchikey="MGWIKFWDIJJFDG-ILTSWSAWSA-N", charge_ph7=-4,
        note="analogue; it is NOT NADPH."),
    Species(
        code="NHD", name="nicotinamide-hypoxanthine-dinucleotide",
        formula="C21 H26 N6 O15 P2",
        inchikey="DGVSIBCCYUVRNA-NNYOXOHSSA-N", charge_ph7=-2,
        alias=("deamido-NAD",)),

    # ---------------- flavins ----------------
    Species(
        code="FAD", name="FAD (oxidised)", formula="C27 H33 N9 O15 P2",
        inchikey="VWWQXMAJTJZDQX-UYBVJOGSSA-N", charge_ph7=-2,
        alias=("FAD+", "FADox", "FAD_oxidized", "flavin-adenine-dinucleotide",
               "flavine-adenine-dinucleotide", "FDA_no"),
        reactive="N5",
        note="OXIDISED FAD, the 3ZDN case. The reactive atom of the flavin is "
             "N5 (NOT C4N, which belongs to NADPH). CAREFUL: the only "
             "published set from the Manchester database is FADH(-), REDUCED, "
             "and its unit is also called 'FAD'."),
    Species(
        code="FDA", name="FADH2 (dihydro, reduced)",
        formula="C27 H35 N9 O15 P2",
        inchikey="YPZRHBJKEMOYQH-UYBVJOGSSA-N", charge_ph7=-2,
        alias=("FADH2", "FADred", "dihydroflavine-adenine-dinucleotide"),
        reactive="N5",
        note="two-electron REDUCED FAD (2 H more than FAD)."),
    Species(
        code="FAS", name="arabino-FAD", formula="C27 H33 N9 O15 P2",
        inchikey="VWWQXMAJTJZDQX-WCVIGVMNSA-N", charge_ph7=-2,
        reactive="N5",
        note="SAME InChIKey skeleton as FAD and different stereochemistry "
             "(arabino). This is why the comparison uses the full InChIKey."),
    Species(
        code="FMN", name="FMN (oxidised)", formula="C17 H21 N4 O9 P",
        inchikey="FVTCRASFADXXNN-SCRDCRAPSA-N", charge_ph7=-2,
        alias=("FMNox", "riboflavin-5'-phosphate", "riboflavin-monophosphate",
               "flavin-mononucleotide"),
        reactive="N5"),
    Species(
        code="FNR", name="FMNH2 (reduced FMN)",
        formula="C17 H23 N4 O9 P",
        inchikey="YTNIXZGTHTVJBW-SCRDCRAPSA-N", charge_ph7=-2,
        alias=("FMNH2", "FMNred", "two-electron-reduced-FMN"),
        reactive="N5",
        note="two-electron reduced FMN. The code is FNR, not 'FMNH2'."),
    Species(
        code="RBF", name="riboflavin (vitamin B2)",
        formula="C17 H20 N4 O6",
        inchikey="AUNGANRZJHBGPY-SCRDCRAPSA-N", charge_ph7=0,
        alias=("riboflavin", "vitamin-B2", "riboflavine"), reactive="N5"),

    # ---------------- other frequent cofactors ----------------
    Species(
        code="SAM", name="S-adenosyl-L-methionine",
        formula="C15 H22 N6 O5 S",
        inchikey="MEFKEPWMEQBLKI-FCKMPRQPSA-N", charge_ph7=1,
        alias=("AdoMet", "S-adenosylmethionine", "SAMe")),
    Species(
        code="SAH", name="S-adenosyl-L-homocysteine",
        formula="C14 H20 N6 O5 S",
        inchikey="ZJUKTBDSGOFHSH-WFMPWKQPSA-N", charge_ph7=0,
        alias=("AdoHcy", "S-adenosylhomocysteine")),
    Species(
        code="PLP", name="pyridoxal-5'-phosphate",
        formula="C8 H10 N O6 P",
        inchikey="NGVDGCNFYWLIFO-UHFFFAOYSA-N", charge_ph7=-2,
        alias=("pyridoxal-5'-phosphate", "vitamin-B6-phosphate", "P5P"),
        reactive="C4A",
        note="it is usually bound covalently to a Lys (Schiff base): molechestra "
             "does NOT model that bond."),
    Species(
        code="TPP", name="thiamine diphosphate",
        formula="C12 H19 N4 O7 P2 S",
        inchikey="AYEKOFBPNLCAJY-UHFFFAOYSA-O", charge_ph7=-2,
        alias=("TDP", "ThDP", "thiamine-diphosphate",
               "thiamine-pyrophosphate"),
        reactive="C2",
        note="the code TDP in the PDB is something else (thymidine "
             "diphosphate): careful when passing --cofactor-resname."),
    Species(
        code="COA", name="coenzyme A", formula="C21 H36 N7 O16 P3 S",
        inchikey="RGJOEKWQDUBAIZ-IBOSZNHHSA-N", charge_ph7=-4,
        alias=("CoA", "coenzyme-A"), reactive="S1P"),
    Species(
        code="ACO", name="acetyl-coenzyme A",
        formula="C23 H38 N7 O17 P3 S",
        inchikey="ZSLZBFCDCINBPY-ZSJPKINUSA-N", charge_ph7=-4,
        alias=("acetyl-CoA", "AcCoA")),
    Species(
        code="HEM", name="heme b (protoporphyrin IX with Fe)",
        formula="C34 H32 Fe N4 O4",
        inchikey="KABFMIBPWCXCRK-RGGAHWMASA-L", charge_ph7=-2,
        alias=("heme", "heme-b", "protoporphyrin-IX-Fe", "HEMB"),
        reactive="FE",
        note="it carries a METAL: GAFF cannot parameterise it, so it is not a "
             "--cofactor. It is built as a BONDED site: five-coordinate with "
             "an axial Cys and Fe(III) high spin with the published package "
             "(--heme-state fe3-hs); any other Cys/His/Met axis or state with "
             "--metal-sites mcpb (MCPB.py + Psi4). See "
             "cofactors/published/README.md."),
    Species(
        code="HEC", name="heme c", formula="C34 H36 Fe N4 O4",
        inchikey="YZTICFPLOXKSQO-RGGAHWMASA-L", charge_ph7=-2,
        alias=("heme-c",), reactive="FE"),
    Species(
        code="BTN", name="biotin", formula="C10 H16 N2 O3 S",
        inchikey="YBJHBAHKTGYVGT-ZKWXMUAHSA-N", charge_ph7=-1,
        alias=("biotin", "vitamin-B7", "vitamin-H")),
    Species(
        code="PQQ", name="pyrroloquinoline quinone",
        formula="C14 H6 N2 O8",
        inchikey="MMXZSJMASHPLLR-UHFFFAOYSA-N", charge_ph7=-3,
        alias=("pyrroloquinoline-quinone", "methoxatin")),
    Species(
        code="H4B", name="tetrahydrobiopterin",
        formula="C9 H15 N5 O3",
        inchikey="FNKQXYHWGSIFBK-RPDRRWSUSA-N", charge_ph7=0,
        alias=("BH4", "tetrahydrobiopterin")),
    Species(
        code="MGD", name="molybdopterin guanine dinucleotide",
        formula="C20 H26 N10 O13 P2 S2",
        inchikey="VQAGYJCYOLHZDH-ILXWUORBSA-N", charge_ph7=None,
        alias=("molybdopterin-guanine-dinucleotide",),
        note="it carries molybdenum; there are published parameters "
             "(Szaleniec)."),
    Species(
        code="B12", name="cobalamin", formula="C62 H89 Co N13 O14 P",
        inchikey="LKVIQTCSMMVGFU-DWSMJLPVSA-N", charge_ph7=None,
        alias=("cobalamin", "vitamin-B12"),
        note="it carries cobalt."),
)


# --------------------------------------------------------------------------- #
# Lookup                                                                       #
# --------------------------------------------------------------------------- #
def _normalise(name: str) -> str:
    """Normalises a name for comparison: upper case, no separators and no
    apostrophes. That way 'NADP+', 'nadp_plus' and "NADP'" all land on the same
    thing."""
    s = str(name).strip().upper()
    s = s.replace("+", "PLUS").replace("(", "").replace(")", "")
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


_INDEX: dict[str, Species] = {}
for _e in SPECIES:
    for _n in _e.names:
        _k = _normalise(_n)
        # the CCD code rules: if two species share an alias, the one that has it
        # as its code wins (e.g. 'FAD' is the code of FAD, not an alias of FDA)
        if _k not in _INDEX or _normalise(_e.code) == _k:
            _INDEX[_k] = _e
del _e, _n, _k


def lookup(name: str | None) -> Species | None:
    """The species a name corresponds to (PDB code, common name, resname of a
    parameter set). None if it is not in the table."""
    if not name:
        return None
    return _INDEX.get(_normalise(name))


def alias_of(name: str) -> list[str]:
    """Every name equivalent to `name` (including the one that was passed).

    It is what the library uses to look for a cofactor already parameterised
    under another resname. If the name is not in the table, it returns only that
    name: equivalences are not invented."""
    e = lookup(name)
    if e is None:
        return [str(name).upper()]
    seen, out = set(), []
    for n in (str(name),) + e.names:
        # only those that can really be a resname (<= 4 characters, which is
        # what fits in a PDB and in a .lib unit)
        token = str(n).upper()
        if len(token) <= 4 and token not in seen:
            seen.add(token)
            out.append(token)
    return out


def same_species(a: str, b: str) -> bool:
    """Do two names designate the same molecule? They are compared by FULL
    InChIKey (see the FAD/FAS note in the module docstring)."""
    ea, eb = lookup(a), lookup(b)
    if ea is None or eb is None:
        return _normalise(a) == _normalise(b)
    return ea.inchikey == eb.inchikey


def describe(name: str) -> str:
    """Informative line for the log."""
    e = lookup(name)
    if e is None:
        return f"'{name}': it is not in the table of known cofactors"
    parts = [f"{e.code} = {e.name}", e.formula]
    if e.charge_ph7 is not None:
        parts.append(f"expected charge at pH 7: {e.charge_ph7:+d}")
    if e.reactive:
        parts.append(f"usual reactive atom: {e.reactive}")
    return " | ".join(parts)


def warn_charge(name: str, charge: int) -> None:
    """Warns if the deduced charge is not the expected one for that species.

    It corrects nothing: the charge is decided by ccd.py reading the bond
    orders, and there can be legitimate reasons for it to differ (protonation
    state of the 2'-phosphate of NADPH, for instance). But if it differs it is
    worth a look, because the typical mistake is to have confused the redox
    state."""
    e = lookup(name)
    if e is None or e.charge_ph7 is None:
        return
    if int(charge) == int(e.charge_ph7):
        return
    LOG.warning(
        "cofactor: '%s' (%s) has a deduced charge of %+d, but the usual one "
        "for %s at pH 7 is %+d.\n"
        "  Check that it is the redox/protonation state you want: %s",
        name, e.code, charge, e.name, e.charge_ph7,
        e.note or "(no note)")


def warn_reactive(name: str, reactive_atom: str | None) -> None:
    """Warns if the requested reactive atom is not the usual one of that
    species.

    The real case: the molechestra default is C4N (NADPH) and in a flavin the
    reactive atom is N5. With C4N the 'reactive distance' would measure an atom
    that does not take part, without anything failing."""
    e = lookup(name)
    if e is None or not e.reactive or not reactive_atom:
        return
    if str(reactive_atom).upper() == e.reactive.upper():
        return
    LOG.warning(
        "cofactor: for %s (%s) the usual reactive atom is %s, and %s is being "
        "used. If it is on purpose, ignore this.",
        e.code, e.name, e.reactive, reactive_atom)


def list_all() -> list[dict]:
    """The whole table as data, one dict per species.

    `molechestra params --cofactor-names` PRINTS the same table, but it does not go
    through here: `paramcache._print_cofactor_names` walks `SPECIES` itself.
    This is the machine-readable form, and what the tests check (F432).
    """
    return [
        {"codigo": e.code, "nombre": e.name, "formula": e.formula,
         "inchikey": e.inchikey, "carga_ph7": e.charge_ph7,
         "reactivo": e.reactive, "alias": list(e.alias), "nota": e.note}
        for e in SPECIES]


# --------------------------------------------------------------------------- #
# Renaming the resname in parameter files                                      #
# --------------------------------------------------------------------------- #
# This is what makes it possible to REUSE parameters saved under another
# resname. The parameters (charges, atom types, force constants) do NOT depend
# on the residue name: it only has to be changed so that tleap finds it under
# the name the complex.pdb of this run uses.

def rename_lib(text: str, old: str, new: str) -> str:
    """Changes the unit name in an AMBER .lib/.off.

    The OFF format repeats the unit name in the index
    (`!!index array str "NPH"`) and in every table header
    (`!entry.NPH.unit.atoms table ...`). ONLY those occurrences are replaced,
    not any appearance of the text (an atom name could match)."""
    old, new = old.strip(), new.strip()
    if old == new:
        return text
    # 1) the index: "NPH" between quotes
    text = re.sub(rf'"{re.escape(old)}"', f'"{new}"', text)
    # 2) the !entry.<UNIT>. headers
    text = re.sub(rf'(?m)^!entry\.{re.escape(old)}\.',
                   f'!entry.{new}.', text)
    # 3) the resname column inside the residues/atoms table: a quoted field at
    #    the start of a data line
    text = re.sub(rf'(?m)^(\s*)"{re.escape(old)}"(\s)',
                   rf'\g<1>"{new}"\g<2>', text)
    return text


def rename_mol2(text: str, old: str, new: str) -> str:
    """Changes the resname in a .mol2 (column 8 of @<TRIPOS>ATOM and the
    @<TRIPOS>SUBSTRUCTURE)."""
    old, new = old.strip(), new.strip()
    if old == new:
        return text
    out, section = [], ""
    for line in text.splitlines():
        if line.startswith("@<TRIPOS>"):
            section = line.strip()
            out.append(line)
            continue
        if section == "@<TRIPOS>ATOM":
            fields = line.split()
            if len(fields) >= 8 and fields[7].rstrip("0123456789") == old:
                # keep the substructure number stuck to the name
                suffix = fields[7][len(old):]
                line = re.sub(rf'(\s){re.escape(fields[7])}(\s|$)',
                              rf'\g<1>{new}{suffix}\g<2>', line, count=1)
        elif section == "@<TRIPOS>SUBSTRUCTURE":
            fields = line.split()
            if len(fields) >= 2 and fields[1].rstrip("0123456789") == old:
                suffix = fields[1][len(old):]
                line = re.sub(rf'(\s){re.escape(fields[1])}(\s|$)',
                              rf'\g<1>{new}{suffix}\g<2>', line, count=1)
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def rename_prep(text: str, old: str, new: str) -> str:
    """Changes the unit name in an AMBER .prep.

    In a .prep the unit is declared on a line `<NAME>  INT     1` and repeated
    on the title line before it; only the declaration is changed."""
    old, new = old.strip(), new.strip()
    if old == new:
        return text
    return re.sub(rf'(?m)^(\s*){re.escape(old)}(\s+INT\s+\d+\s*)$',
                  rf'\g<1>{new}\g<2>', text)


def rename_file(path, old: str, new: str) -> bool:
    """Renames the residue/unit in a parameter file, according to its type.

    Returns True if anything changed. A .frcmod carries no resname (they are
    parameters per atom TYPE), so there is nothing to do there."""
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return False
    suf = p.suffix.lower()
    if suf in (".frcmod", ".dat", ".map"):
        return False
    text = p.read_text(encoding="utf-8", errors="replace")
    if suf in (".lib", ".off"):
        new_text = rename_lib(text, old, new)
    elif suf == ".mol2":
        new_text = rename_mol2(text, old, new)
    elif suf in (".prep", ".prepi", ".prepin", ".in", ".prp"):
        new_text = rename_prep(text, old, new)
    else:
        return False
    if new_text == text:
        return False
    p.write_text(new_text, encoding="utf-8", newline="\n")
    return True
