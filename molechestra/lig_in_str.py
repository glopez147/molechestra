"""lig_in_str.py - the ligand already sits in the input structure
(--lig-in-str RESNAME, F840-F842).

THE CASE
--------
A crystal with its ligand bound, or a complex docked beforehand with another
program: the pose is already known, and docking it again with Vina would at
best reproduce it and at worst replace it. With `--lig-in-str RES` the copy of
residue RES in the input structure IS the pose: 'recprep' and 'dock' are
skipped (logged and recorded in state.json, never silently), the ligand is
parameterised as always and 'placepose' writes the structure's coordinates in
the atom order of the .lib.

WHAT COMES FROM WHERE
---------------------
From the structure, ONLY the coordinates of the heavy atoms. The chemistry
(bond orders, formal charge, hydrogens) never comes from the geometry: a PDB
carries none of it, and perceiving it from distances is the mistake the
project closed long ago (decision "the docking ligand always from SMILES").
The chemistry comes, in this order (F841):

  1. --smiles, if it was passed: it ALWAYS wins, even if RES is in the CCD.
  2. the definition of RES in the wwPDB Chemical Component Dictionary, with
     its hydrogens: the one the input mmCIF carries (`_chem_comp_atom` +
     `_chem_comp_bond`), or else the component file from RCSB, downloaded
     once into <work>/ccd/RES.cif (a failed download is said, and the file
     can be put there by hand). It is used with a WARNING: the CCD
     protonation is the one of the ideal component (usually the neutral
     molecule), not necessarily the species at the pH of the run.
  3. neither: the structure is read first (copy, heavy atoms, formula) and
     the SMILES is ASKED for on the terminal; without a terminal (batch,
     nohup) it stops saying what it read and which flag to add.

The heavy atoms of the structure must be exactly those of that chemistry
(same count, same elements, same connectivity): otherwise it aborts. The
hydrogens the file may carry (a docking output) are dropped and rebuilt from
the chemistry, with RDKit's coordinates for them (AddHs addCoords); the
minimisation of the MD protocol relaxes them. Stereocentres the chemistry
leaves unspecified take the configuration of the structure (warned); one
specified differently from the structure aborts.

CHARGES: 'param' computes them as always, on the SMILES conformer of
'ligprep' (ETKDG, seed 42) and not on the crystal geometry, so the same
molecule gets the same parameters whether its pose was docked or read.
"""
from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")

FLAG = "--lig-in-str"

#: stages that only exist to dock: with the pose in the structure they are
#: skipped: `pipeline.mark_skipped` records them, never as completed stages
SKIPPED_STAGES = ("recprep", "dock")
SKIP_REASON = "ligand pose taken from the input structure (--lig-in-str)"

#: where a CCD component is downloaded from when the input does not carry its
#: definition (RCSB file service of the wwPDB Chemical Component Dictionary)
CCD_URL = "https://files.rcsb.org/ligands/download/{code}.cif"
CCD_TIMEOUT_S = 30

#: names docking programs give to ANY ligand: if one of them is also a CCD
#: code (LIG is), the CCD molecule is not the docked one. Only used to word
#: the error message.
GENERIC_RESNAMES = ("LIG", "UNL", "UNK", "MOL", "DRG", "INH", "UNX", "LGD")

#: flags that need poses from a docking, or several ligands docked together
_INCOMPATIBLE = {
    "extra_ligand": "--extra-ligand (ligands docked together in one box)",
    "use_pose": "--use-pose (there are no docking poses to choose from)",
    "review_pose": "--review-pose (there are no docking poses)",
    "select_by": "--select-by (there is one pose: the structure's)",
    "flex_residues": "--flex-residues (flexible side chains come from the "
                     "docking)",
}

#: docking-only flags: with the pose in the structure they change nothing
_IGNORED = {
    "dock_preset": "--dock-preset", "exhaustiveness": "--exhaustiveness",
    "dock_engine": "--dock-engine", "vina_gpu_bin": "--vina-gpu-bin",
    "gpu_thread": "--gpu-thread", "gpu_search_depth": "--gpu-search-depth",
    "gpu_box_limit": "--gpu-box-limit", "poses": "--poses",
    "energy_range": "--energy-range", "min_rmsd": "--min-rmsd",
    "dock_runs": "--dock-runs", "spacing": "--spacing",
    "max_evals": "--max-evals", "sf": "--sf", "pockets": "--pockets",
    "pocket_pad": "--pocket-pad", "pocket_min_score": "--pocket-min-score",
    "review_pocket": "--review-pocket", "dock_waters": "--dock-waters",
    "metal_water": "--metal-water",
}


# --------------------------------------------------------------------------- #
# The flag                                                                     #
# --------------------------------------------------------------------------- #
def resname(args) -> str | None:
    v = getattr(args, "lig_in_str", None)
    return (str(v).strip().upper() or None) if v else None


def active(ctx) -> bool:
    """True if THIS system takes its pose from the input structure: the flag,
    or what state.json recorded (re-entering a stage without repeating it)."""
    if resname(ctx.args):
        return True
    meta = (getattr(getattr(ctx, "state", None), "data", None) or {}).get(
        "meta") or {}
    return bool(meta.get("lig_in_str"))


def check_options(ctx) -> None:
    """Before any stage, after the inheritance: what makes no sense with a
    pose that is already given aborts; docking-only flags are ignored with a
    warning (they may come from a shared --config)."""
    a = ctx.args
    res = resname(a)
    if not res:
        return
    from .resnames import WATER
    if getattr(a, "no_ligand", False):
        raise PreflightError(
            f"{FLAG} {res} and --no-ligand contradict each other: either the "
            "ligand of the structure goes into the system or there is no "
            "ligand.")
    if res in WATER:
        raise PreflightError(f"{FLAG} {res}: that is water, not a ligand.")
    cof = getattr(a, "cofactor_resname", None)
    if cof and str(cof).upper() == res:
        raise PreflightError(
            f"{FLAG} {res} is also --cofactor-resname: one residue cannot be "
            "the cofactor (part of the receptor, with its own parameters) and "
            "the ligand at the same time. Pick which one it is.")
    ref = getattr(a, "ligand_ref_resname", None)
    if ref and str(ref).upper() != res:
        raise PreflightError(
            f"{FLAG} {res} and --ligand-ref-resname {ref} name two different "
            "residues as the ligand. With the pose taken from the structure "
            f"the reference ligand IS {res}: drop --ligand-ref-resname.")
    bad = []
    for dest, why in _INCOMPATIBLE.items():
        v = getattr(a, dest, None)
        if v not in (None, False, "", []):
            bad.append(why)
    n = getattr(a, "n_lig_copies", None)
    if n is not None and int(n) != 1:
        bad.append(f"--n-lig-copies {n} (the structure gives the pose of ONE "
                   "copy)")
    if bad:
        raise PreflightError(
            f"{FLAG} {res} takes the pose from the input structure, so there "
            "is no docking. It cannot be combined with:\n    "
            + "\n    ".join(bad)
            + f"\n  Remove those options, or drop {FLAG} to dock the ligand "
            "from its SMILES.")
    ignored = [flag for dest, flag in _IGNORED.items()
               if getattr(a, dest, None) not in (None, False, "")]
    if ignored:
        LOG.warning("%s: there is no docking (the pose is the structure's); "
                    "ignoring: %s", FLAG, ", ".join(ignored))


def reject_command(ctx, command: str) -> None:
    """Subcommands that work on a docking (or run many of them)."""
    if not active(ctx):
        return
    why = {"redock": "compares docked poses against a known one",
           "crossdock": "docks ligands of other structures",
           "modes": "groups the docking poses into binding modes",
           "batch": "docks many SMILES into one receptor"}.get(command)
    if why:
        raise PreflightError(
            f"'{command}' {why}, and this system takes its pose from the "
            f"input structure ({FLAG}): no docking is run. Use it on a "
            "system prepared by docking (without the flag).")


# --------------------------------------------------------------------------- #
# Stage 'separate': the copy of the ligand in the structure                    #
# --------------------------------------------------------------------------- #
def _is_h(at) -> bool:
    el = (at.element or "").strip().upper()
    if el:
        return el in ("H", "D")
    return at.name.lstrip("0123456789")[:1].upper() in ("H", "D")


def _is_d(at) -> bool:
    """Deuterium: element column 'D' (a neutron structure), or an atom name
    that starts with D when the file has no element column."""
    el = (at.element or "").strip().upper()
    if el:
        return el == "D"
    return at.name.lstrip("0123456789")[:1].upper() == "D"


def _element(at) -> str:
    return (at.element or at.name.lstrip("0123456789")[:1]).strip()


#: AutoDock 4 / Vina atom types that NO chemical element shares (F843, item 9
#: of the review). In a pdbqt the type is at columns 78-79 (`dockengines`
#: `_TYPE_COL = 77`, Meeko `writer.py`; `dockparams` reads it as `line[77:79]`)
#: and the element column a PDB reader uses is 77-78, so the two overlap by
#: one character. MEASURED on a pdbqt renamed to .pdb: a two-letter type
#: leaves its FIRST letter there and is read as the right element ('HD' -> H,
#: 'NA' -> N, 'OA' -> O), but the one-letter 'A' of every aromatic carbon is
#: read as an element called 'A'. A converter that copies the type into 77-78
#: puts them all in, and then 'HD' is neither 'H' nor 'D' and a polar hydrogen
#: counts as a heavy atom. Types of AutoDock 4.2 (`AD4_parameters.dat` and the
#: AD4.2 user guide; the same ones Meeko writes).
AUTODOCK_ONLY_TYPES = frozenset({"A", "HD", "NS", "OA", "SA"})
#: AutoDock types that collide with an element symbol (sodium, osmium,
#: hassium): they are read as types only when the same residue carries one of
#: the unambiguous ones, never on their own. 'CA' is NOT here: in AutoDock
#: too, CA is calcium.
AUTODOCK_ELEMENT_LIKE = frozenset({"NA", "OS", "HS"})
#: tolerance for a coordinate that has to be the structure's one: the PDB
#: format writes coordinates with 3 decimals
POSE_TOL_A = 1e-3

_SYMBOLS: frozenset | None = None


def _element_symbols() -> frozenset:
    """The chemical element symbols, upper case, from RDKit's periodic table
    (the same one the molecule is built with). Empty if RDKit is not there:
    then the element column is not checked here and the formula check of
    `build_pose` is the one that speaks."""
    global _SYMBOLS
    if _SYMBOLS is None:
        try:
            from rdkit import Chem
            pt = Chem.GetPeriodicTable()
            _SYMBOLS = frozenset(pt.GetElementSymbol(z).upper()
                                 for z in range(1, 119))
        except Exception as e:                      # noqa: BLE001
            LOG.debug("lig_in_str: no periodic table (%s): the element "
                      "column is not checked", e)
            _SYMBOLS = frozenset()
    return _SYMBOLS


def check_element_column(atoms: list, res: str, label: str) -> None:
    """Abort if the element column of the ligand is not made of chemical
    elements: AutoDock types of a pdbqt first (they have their own message,
    because the file says what it is), then anything else. An element column
    that is EMPTY is not an error, but the element is then guessed from the
    first letter of the atom name, which is wrong for Cl, Br, Zn...: warned."""
    syms = {_element(x).strip().upper() for x in atoms}
    if syms & AUTODOCK_ONLY_TYPES:
        found = sorted(syms & (AUTODOCK_ONLY_TYPES | AUTODOCK_ELEMENT_LIKE))
        raise PreflightError(
            f"{FLAG} {res} ({label}): the element column (77-78) carries "
            f"AutoDock atom types, not chemical elements ({', '.join(found)})"
            ": the file comes from a pdbqt (AutoDock/Vina) that was renamed "
            "or converted without re-assigning the elements.\n"
            "  They are not elements: 'A' is an aromatic carbon, 'HD' a polar "
            "hydrogen (neither 'H' nor 'D', so it would count as a heavy "
            "atom), 'OA'/'NA'/'SA' the H-bond accepting O/N/S ('NA' read as "
            "an element is sodium).\n"
            "  Write the pose again as a .pdb/.sdf with chemical elements in "
            "that column (Open Babel reads a pdbqt: "
            "`obabel -ipdbqt pose.pdbqt -opdb -O pose.pdb`), or fix the "
            "column by hand. Only the coordinates are taken from the file.")
    blank = [x for x in atoms if not (x.element or "").strip()]
    if blank:
        LOG.warning(
            "separate: %s %s: %d atom(s) have no element column (77-78), so "
            "their element is guessed from the first letter of the atom name "
            "(%s...). That guess is wrong for two-letter elements (Cl, Br, "
            "Zn, Fe, Mg, Se): if the ligand has one, write the element "
            "column.", res, label,
            len(blank), ", ".join(x.name for x in blank[:4]))
    known = _element_symbols()
    if not known:
        return
    bad = [(x.name, _element(x)) for x in atoms
           if _element(x).strip().upper() not in known
           and not _is_h(x)]
    if bad:
        shown = ", ".join(f"{n} -> '{e}'" for n, e in bad[:5])
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        raise PreflightError(
            f"{FLAG} {res} ({label}): the element of {len(bad)} atom(s) is "
            f"not a chemical element: {shown}{more}.\n"
            "  molechestra reads the element of each atom from the element column "
            "(77-78) of the file, and from the first letter of the atom name "
            "only when that column is empty. Fix the input structure.")


def heavy_formula(elements) -> str:
    """Hill-order formula of a list of element symbols (C, H first)."""
    from collections import Counter
    c = Counter(e.strip().capitalize() for e in elements)
    keys = ([k for k in ("C", "H") if k in c]
            + sorted(k for k in c if k not in ("C", "H")))
    return " ".join(f"{k}{c[k] if c[k] > 1 else ''}" for k in keys)


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def extract(ctx, all_atoms: list) -> dict:
    """Pick the copy of the ligand, check it can be used and write its heavy
    atoms (original names and coordinates) to lig_struct_raw.pdb.

    Returns the provenance record that 'separate' stores in state.json."""
    from . import pdbio
    from .s01_separate import choose_ligand_copy, is_metal

    a = ctx.args
    p = ctx.paths
    res = resname(a)
    atoms = [x for x in all_atoms if x.resname.upper() == res]
    if not atoms:
        present = sorted({x.resname for x in all_atoms
                          if x.record == "HETATM"})
        raise PreflightError(
            f"{FLAG} {res}: there is no residue '{res}' in the input "
            f"structure.\n  HETATM resnames present: "
            f"{', '.join(present) or 'none'}\n"
            "  Give the resname the ligand has in the file.")
    label, copy = choose_ligand_copy(
        atoms, res, getattr(a, "ligand_ref_copy", None), context=FLAG)
    others = sorted({f"{x.chain}:{x.resseq}{x.icode}" for x in atoms}
                    - {label})
    if others:
        LOG.info("separate: %s %s is the pose; the other %d copy/copies of "
                 "%s (%s) are dropped, like any HETATM that is not the "
                 "cofactor.", res, label, len(others), res, ", ".join(others))
    # F843 (item 9): what the element column says has to be elements. A pdbqt
    # converted to pdb carries AutoDock types there, and 'HD' passed as a
    # heavy atom. Before the metal check: in such a file 'NA'/'CA' are not
    # sodium and calcium either.
    check_element_column(copy, res, label)
    if any(is_metal(x) for x in copy):
        raise PreflightError(
            f"{FLAG} {res}: the residue contains a metal. A metal site is "
            "not a ligand parameterised with GAFF2: see --keep-ions and "
            "--metal-sites.")
    heavy = [x for x in copy if not _is_h(x)]
    dropped_h = len(copy) - len(heavy)
    dropped_d = sum(1 for x in copy if _is_d(x))
    if not heavy:
        raise PreflightError(f"{FLAG} {res} ({label}) has no heavy atoms.")

    # F8 resolves alternate conformations per residue (highest occupancy).
    # For the ligand that choice IS the starting pose of the whole MD: it is
    # said and recorded.
    key = (copy[0].chain, copy[0].resseq, copy[0].icode)
    alts = sorted({x.altloc for x in pdbio.iter_atoms(p.full_pdb,
                                                      keep_altloc=True)
                   if x.resname.upper() == res and x.altloc
                   and (x.chain, x.resseq, x.icode) == key})
    altloc = None
    if alts:
        kept = sorted({x.altloc for x in copy if x.altloc})
        # which conformation F8 chose: asked of the rule itself, not
        # re-implemented here (and `kept` is not it: it may carry more than
        # one altloc, see below)
        main = pdbio.altloc_per_residue(p.full_pdb).get(
            (copy[0].chain, copy[0].resseq, copy[0].icode,
             copy[0].resname), kept[0] if kept else "")
        altloc = {"present": alts, "kept": kept, "chosen": main}
        LOG.warning(
            "separate: %s %s has alternate conformations (%s); the pose is "
            "the one with the highest mean occupancy, altloc %s (the F8 rule, "
            "the same as for the protein). If the other one is the pose you "
            "want, keep only that conformation in the input file.",
            res, label, ", ".join(alts), main or "-")
        if len(kept) > 1:
            # F8 completes a residue with the atoms the chosen conformation
            # does not have (pdbio.iter_atoms). For a side chain that is an
            # accepted heuristic; for the ligand the result IS the starting
            # pose of the whole MD, and it is a conformation that the crystal
            # does not contain. Said loudly, recorded, and said in `methods`.
            mixed = sorted({x.name for x in copy
                            if x.altloc and x.altloc != main})
            altloc["composite"] = mixed
            LOG.warning(
                "separate: %s %s: the pose is COMPOSITE. The conformation "
                "with the highest mean occupancy (altloc %s) does not have "
                "every atom of the residue, so %d atom(s) (%s) were taken "
                "from another one (%s): the starting pose is a mixture that "
                "does not exist as such in the crystal. Keep ONE "
                "conformation, complete, in the input file if you want a "
                "real pose.", res, label, main, len(mixed), ", ".join(mixed),
                ", ".join(k for k in kept if k != main))

    # partial occupancy without altlocs (a site shared with waters or
    # another ligand): the pose is only part of the crystal; said, recorded
    occs = [_occupancy(x) for x in heavy]
    occs = [o for o in occs if o is not None]
    occupancy = round(sum(occs) / len(occs), 3) if occs else None
    if occupancy is not None and occupancy < 1.0:
        LOG.warning(
            "separate: %s %s has a mean occupancy of %.2f: in the crystal "
            "the site is only partly this ligand (the rest may be waters or "
            "another conformation, which may also be in the file). The MD "
            "starts from it at full occupancy.", res, label, occupancy)
    if alts and altloc is not None:
        tie = _altloc_tie(p.full_pdb, key, res)
        if tie:
            altloc["tie"] = tie
            LOG.warning(
                "separate: %s %s: the alternate conformations %s have the "
                "SAME mean occupancy; the first one was kept, an arbitrary "
                "choice. Keep only the one you want in the input file.",
                res, label, ", ".join(tie))

    _check_not_covalent(a, copy, res, label, all_atoms)

    out = p.lig_struct_raw
    pdbio.write_pdb(out, heavy, ter_between_chains=False)
    info = {"resname": res, "copy": label, "n_heavy": len(heavy),
            "heavy_formula": heavy_formula(_element(x) for x in heavy),
            "file": out.name, "md5": md5(out),
            "input_h_dropped": dropped_h, "input_d_dropped": dropped_d,
            "altloc": altloc, "occupancy": occupancy}
    if dropped_d:
        # F843 (item 9): a neutron structure brings D. It goes out with the
        # other hydrogens and comes back as H: said, not found out later.
        LOG.warning(
            "separate: %s %s carries %d deuterium atom(s) (element D). They "
            "are dropped like any hydrogen of the input and rebuilt as H "
            "from the chemistry: the isotope is NOT kept (the force field "
            "and the prmtop use the mass of hydrogen), and their POSITIONS, "
            "which in a neutron structure are experimental data, are "
            "replaced by the ones RDKit builds. If the deuteration is the "
            "point of the experiment, this system does not reproduce it.",
            res, label, dropped_d)
    if dropped_h:
        LOG.info("separate: %s %s carried %d hydrogen(s): they are dropped "
                 "and rebuilt from the chemistry (SMILES or CCD).", res,
                 label, dropped_h)
    LOG.info("separate: ligand pose from the structure = %s %s, %d heavy "
             "atoms (%s) -> %s", res, label, len(heavy),
             info["heavy_formula"], out.name)
    return info


def check_input_h(info: dict, built: dict) -> None:
    """A structure that carried H (a docking output brings those of the
    species it docked) with a count other than the chemistry's: the pose was
    produced for another protonation state or tautomer. Warned and recorded
    in `info`; the pose is still used."""
    n_in = info.get("input_h_dropped") or 0
    if n_in and n_in != built["n_h"]:
        info["input_h_vs_chemistry"] = [n_in, built["n_h"]]
        LOG.warning(
            "separate: %s %s carried %d H and the chemistry has %d: the pose "
            "was produced for ANOTHER protonation state (or tautomer) than "
            "the one to simulate. It is used as it is; check that the "
            "species is the one you want.", info["resname"], info["copy"],
            n_in, built["n_h"])


def _occupancy(atom) -> float | None:
    """Occupancy column (55-60) of the original PDB line; None if absent."""
    try:
        return float(atom.raw[54:60])
    except (ValueError, TypeError, AttributeError):
        return None


def _altloc_tie(full_pdb: Path, key: tuple, res: str) -> list[str]:
    """Altlocs of residue `key` that share the highest mean occupancy (F8
    then keeps the first of them); [] if there is a single best one."""
    from . import pdbio
    occ: dict[str, list[float]] = {}
    for x in pdbio.iter_atoms(full_pdb, keep_altloc=True):
        if x.resname.upper() == res and x.altloc \
                and (x.chain, x.resseq, x.icode) == key:
            o = _occupancy(x)
            if o is not None:
                occ.setdefault(x.altloc, []).append(o)
    mean = {k: sum(v) / len(v) for k, v in occ.items()}
    if not mean:
        return []
    top = max(mean.values())
    tied = sorted(k for k, v in mean.items() if v == top)
    return tied if len(tied) > 1 else []


def _link_records(structure: Path) -> list[dict]:
    """LINK records of a PDB file (fixed columns, PDB format v3.3)."""
    out: list[dict] = []
    try:
        lines = Path(structure).read_text(encoding="utf-8",
                                          errors="replace").splitlines()
    except OSError:
        return out
    for ln in lines:
        if not ln.startswith("LINK  ") or len(ln) < 56:
            continue
        try:
            out.append({"atom1": ln[12:16].strip(), "res1": ln[17:20].strip(),
                        "chain1": ln[21:22].strip(), "num1": int(ln[22:26]),
                        "atom2": ln[42:46].strip(), "res2": ln[47:50].strip(),
                        "chain2": ln[51:52].strip(), "num2": int(ln[52:56])})
        except ValueError:
            continue
    return out


def _check_not_covalent(a, copy, res, label, all_atoms) -> None:
    """A ligand covalently bound to the protein is out of scope. Only the
    bonds the file DECLARES count (mmCIF `_struct_conn` covale, PDB LINK to a
    non-metal), as everywhere in molechestra: a short contact is not a bond."""
    from . import modres
    from .resnames import WATER
    from .s01_separate import is_metal

    s = getattr(a, "structure", None)
    structure = Path(s) if s else None
    if structure is None:
        return
    chain, num = copy[0].chain, copy[0].resseq
    bonds = list(modres.covalent_bonds(structure))
    if structure.suffix.lower() not in (".cif", ".mmcif"):
        by_key = {(x.chain, x.resseq, x.name): x for x in all_atoms}
        for e in _link_records(structure):
            metal = any(
                (x := by_key.get((e["chain" + k], e["num" + k],
                                  e["atom" + k]))) is not None
                and is_metal(x) for k in ("1", "2"))
            if not metal:                     # coordination is not covalent
                bonds.append(e)
    for e in bonds:
        for s_, o in (("1", "2"), ("2", "1")):
            if (e["res" + s_].upper() == res and e["chain" + s_] == chain
                    and e["num" + s_] == num and e["res" + o] not in WATER
                    and not (e["res" + o].upper() == res
                             and e["chain" + o] == chain
                             and e["num" + o] == num)):
                raise PreflightError(
                    f"{FLAG} {res} ({label}) is COVALENTLY bound to "
                    f"{e['res' + o]} {e['chain' + o]}{e['num' + o]} "
                    f"({e['atom' + s_]}-{e['atom' + o]}, declared in the "
                    "input file). A covalent ligand is out of scope of this "
                    "flag: parameterising it as a free molecule would leave "
                    "the residue with an H it does not have and the ligand "
                    "free to drift away.\n"
                    "  molechestra handles covalent bonds only for the catalogued "
                    "cofactors, declared with --cofactor-resname ('molechestra "
                    "params --covalent' lists them). For a covalent inhibitor "
                    "there is no route yet.")


# --------------------------------------------------------------------------- #
# The chemistry: --smiles > CCD > ask (F841)                                   #
# --------------------------------------------------------------------------- #
def _default_urlopen(url, timeout=None):
    import urllib.request
    return urllib.request.urlopen(url, timeout=timeout)


def _is_interactive() -> bool:
    return bool(getattr(sys.stdin, "isatty", lambda: False)())


def _input(prompt: str) -> str:
    return input(prompt)


#: formal charge from the bond-order sum (hydrogens included): the usual
#: neutral valence(s) of each element give 0, one bond more an onium (+1),
#: one bond fewer an anion (-1); tetracoordinate boron is a borate (-1).
#: Only used when the definition carries no per-atom charge (the entry mmCIF
#: does not; the component file does), and every result is then checked
#: against the net charge and H count of `_chem_comp.formula`: a definition
#: missing an H would otherwise turn an amine or an alcohol into an anion.
#: Anything outside the table, or no formula to check: not used.
_CHARGE_BY_VALENCE = {
    "C": {4: 0}, "N": {3: 0, 4: 1, 2: -1}, "O": {2: 0, 1: -1, 3: 1},
    "S": {2: 0, 4: 0, 6: 0, 1: -1, 3: 1}, "SE": {2: 0, 1: -1},
    "P": {3: 0, 5: 0, 4: 1}, "B": {3: 0, 4: -1},
    "F": {1: 0, 0: -1}, "CL": {1: 0, 0: -1}, "BR": {1: 0, 0: -1},
    "I": {1: 0, 0: -1}, "H": {1: 0}, "SI": {4: 0},
}


def smiles_from_definition(defn: dict) -> tuple[str, int]:
    """(SMILES, formal charge) of a CCD definition with its hydrogens.

    Raises ValueError if the definition cannot fix the chemistry (no
    hydrogens, an element outside the table, an impossible valence)."""
    from rdkit import Chem

    from . import ccd
    atoms, bonds = defn["atoms"], defn["bonds"]
    if not any(x["element"].upper() in ("H", "D") for x in atoms):
        raise ValueError("the definition carries no hydrogens, so it does "
                         "not fix the protonation")
    if defn.get("unreadable_bonds"):
        raise ValueError("bond(s) without a single/double/triple order: "
                         + ", ".join(defn["unreadable_bonds"]))
    idx = {}
    rw = Chem.RWMol()
    for x in atoms:
        at = Chem.Atom(x["element"].strip().capitalize())
        at.SetNoImplicit(True)
        idx[x["name"]] = rw.AddAtom(at)
    order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
             3: Chem.BondType.TRIPLE}
    vsum = {x["name"]: 0 for x in atoms}
    for b in bonds:
        if b["a1"] not in idx or b["a2"] not in idx or b["order"] not in order:
            raise ValueError(f"bond {b['a1']}-{b['a2']} cannot be read")
        rw.AddBond(idx[b["a1"]], idx[b["a2"]], order[b["order"]])
        vsum[b["a1"]] += b["order"]
        vsum[b["a2"]] += b["order"]
    from_valence = False
    for x in atoms:
        q = x.get("charge")
        if q is None:
            from_valence = True
            el = x["element"].strip().upper()
            q = _CHARGE_BY_VALENCE.get(el, {}).get(vsum[x["name"]])
            if q is None:
                raise ValueError(
                    f"atom {x['name']} ({el}, bond-order sum "
                    f"{vsum[x['name']]}): its formal charge does not follow "
                    "from the valence")
        rw.GetAtomWithIdx(idx[x["name"]]).SetFormalCharge(int(q))
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)

    # the definition must reproduce its own _chem_comp.formula (H count and
    # net charge): that is what makes a charge derived from the valence safe
    formula = defn.get("formula")
    if formula:
        want, want_q = ccd.parse_formula(formula)
        got: dict[str, int] = {}
        for x in atoms:
            el = x["element"].strip().upper()
            got[el] = got.get(el, 0) + 1
        if got != want or Chem.GetFormalCharge(mol) != want_q:
            raise ValueError(
                f"the atoms and charges of the definition "
                f"({_formula_text(got, Chem.GetFormalCharge(mol))}) do not "
                f"reproduce its _chem_comp.formula ({formula})")
    elif from_valence:
        raise ValueError("no per-atom charges and no _chem_comp.formula to "
                         "check the charges derived from the valence")

    _set_ccd_stereo(mol, atoms, bonds, idx)
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol), Chem.GetFormalCharge(mol)


def _formula_text(counts: dict, charge: int) -> str:
    els = sorted(counts, key=lambda e: (e != "C", e != "H", e))
    txt = " ".join(f"{e}{counts[e]}" for e in els)
    return txt + (f" {charge:+d}" if charge else "")


def _skeleton_ranks(mol) -> list[int]:
    """Canonical ranks of the heavy-atom graph with elements only (no bond
    orders, charges or H): two neighbours with the same rank differ only by
    where a definition put an H or a double bond (the two O of a COOH)."""
    from rdkit import Chem
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    pos = {i: k for k, i in enumerate(heavy)}
    rw = Chem.RWMol()
    for i in heavy:
        at = Chem.Atom(mol.GetAtomWithIdx(i).GetAtomicNum())
        at.SetNoImplicit(True)
        rw.AddAtom(at)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            rw.AddBond(pos[i], pos[j], Chem.BondType.SINGLE)
    sk = rw.GetMol()
    sk.UpdatePropertyCache(strict=False)
    ranks = list(Chem.CanonicalRankAtoms(sk, breakTies=False))
    out = [-1] * mol.GetNumAtoms()
    for i, k in pos.items():
        out[i] = ranks[k]
    return out


def _set_ccd_stereo(mol, atoms, bonds, idx) -> None:
    """Carry the R/S (`_chem_comp_atom.pdbx_stereo_config`) and E/Z
    (`_chem_comp_bond.pdbx_stereo_config`) of the CCD definition onto `mol`
    (with its H), so that a structure with another stereoisomer aborts.

    Only stereo the HEAVY skeleton supports is carried: a centre whose
    neighbours differ only by where the definition put an H or a double bond
    (the P of a neutral phosphate, a C=N-H) is a property of that drawing,
    not of the molecule, and is left to the structure. Each label is set by
    trying both parities until the CIP labeller (rdCIPLabeler, the new
    algorithm) gives it back; ValueError if it cannot be reproduced."""
    from rdkit import Chem
    from rdkit.Chem import rdCIPLabeler

    ranks = _skeleton_ranks(mol)

    def heavy_nbrs(i, but=None):
        return [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()
                if n.GetAtomicNum() > 1 and n.GetIdx() != but]

    centres = {}
    for x in atoms:
        if not x.get("stereo"):
            continue
        i = idx[x["name"]]
        nb = heavy_nbrs(i)
        nb_all = [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]
        n_h = len(nb_all) - len(nb)
        r = [ranks[j] for j in nb]
        if n_h <= 1 and len(set(r)) == len(r):
            centres[i] = x["stereo"]
    dbl = {}
    for b in bonds:
        if not b.get("stereo") or b["order"] != 2:
            continue
        i, j = idx[b["a1"]], idx[b["a2"]]
        ni, nj = heavy_nbrs(i, j), heavy_nbrs(j, i)
        if not ni or not nj:
            continue
        if len({ranks[k] for k in ni}) != len(ni) or \
                len({ranks[k] for k in nj}) != len(nj):
            continue
        bd = mol.GetBondBetweenAtoms(i, j)
        bd.SetStereoAtoms(ni[0], nj[0])
        dbl[bd.GetIdx()] = b["stereo"]
    if not centres and not dbl:
        return
    for i in centres:
        mol.GetAtomWithIdx(i).SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    for k in dbl:
        mol.GetBondWithIdx(k).SetStereo(Chem.BondStereo.STEREOTRANS)
    flip_a = {Chem.ChiralType.CHI_TETRAHEDRAL_CW:
              Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
              Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
              Chem.ChiralType.CHI_TETRAHEDRAL_CW}
    flip_b = {Chem.BondStereo.STEREOTRANS: Chem.BondStereo.STEREOCIS,
              Chem.BondStereo.STEREOCIS: Chem.BondStereo.STEREOTRANS}
    # a CIP label may depend on another centre's: a few passes settle it
    for _ in range(len(centres) + len(dbl) + 1):
        rdCIPLabeler.AssignCIPLabels(mol)
        bad = False
        for i, want in centres.items():
            a = mol.GetAtomWithIdx(i)
            if (a.GetPropsAsDict().get("_CIPCode") or "?") != want:
                a.SetChiralTag(flip_a[a.GetChiralTag()])
                bad = True
        for k, want in dbl.items():
            bd = mol.GetBondWithIdx(k)
            if (bd.GetPropsAsDict().get("_CIPCode") or "?") != want:
                bd.SetStereo(flip_b[bd.GetStereo()])
                bad = True
        if not bad:
            return
    raise ValueError("the R/S or E/Z labels of the definition could not be "
                     "reproduced")


def find_ccd(ctx, res: str, urlopen=None, skip_structure=False) -> dict:
    """The CCD definition of `res`: from the input mmCIF, from the cache
    <work>/ccd/RES.cif, or downloaded from RCSB into that cache.

    Returns {"definition", "source", "file", "md5", "date", "url"}, or
    {"why": reason} if there is none (a failed download is logged)."""
    from . import ccd
    s = getattr(ctx.args, "structure", None)
    structure = Path(s) if s else None
    if structure is not None and structure.exists() and not skip_structure:
        defn = ccd.component_definition(structure, res)
        if defn:
            dates = [r.get("revision_date") for r in ccd.read_loop(
                structure, "_pdbx_audit_revision_history")
                if r.get("revision_date")]
            return {"definition": defn, "file": structure.name,
                    "source": "_chem_comp_atom/_chem_comp_bond of the input "
                              f"structure {structure.name}",
                    "md5": md5(structure),
                    "date": max(dates) if dates else None, "url": None}
    cache = ctx.paths.ccd_component(res)
    url = CCD_URL.format(code=res)
    if not cache.exists():
        try:
            with (urlopen or _default_urlopen)(url, timeout=CCD_TIMEOUT_S) \
                    as resp:
                data = resp.read()
        except Exception as e:  # noqa: BLE001 - any network failure
            LOG.warning(
                "%s %s: the input structure does not carry the CCD definition "
                "of %s and it could not be downloaded (%s: %s). To use the "
                "CCD offline, save that file as %s and run again; or pass "
                "--smiles.", FLAG, res, res, url, e, cache)
            return {"why": f"its CCD definition could not be downloaded "
                           f"({url}: {e})"}
        if not data.lstrip().startswith(b"data_"):
            return {"why": f"{url} did not return a CCD component (is {res} "
                           "a CCD code?)"}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        LOG.info("%s %s: CCD component downloaded from %s -> %s", FLAG, res,
                 url, cache)
    defn = ccd.component_definition(cache, res)
    if not defn:
        return {"why": f"the CCD file {cache.name} has no atoms for {res} "
                       "(placeholder codes such as UNL define none)"}
    return {"definition": defn, "file": f"{cache.parent.name}/{cache.name}",
            "source": f"wwPDB CCD component file {cache.name} ({url})",
            "md5": md5(cache),
            "date": ccd.read_item(cache, "_chem_comp.pdbx_modified_date"),
            "url": url}


def resolve_chemistry(ctx, info: dict, urlopen=None) -> dict:
    """Decide where the chemistry of the ligand comes from (F841) and leave
    the SMILES in `args.smiles`. Called by 'separate' AFTER reading the
    structure, so that whatever it asks for can say what was read.

    Returns the record stored in meta.ligand_chemistry."""
    a = ctx.args
    res = info["resname"]
    if getattr(a, "smiles", None):
        meta = (ctx.state.data.get("meta") or {}).get("ligand_chemistry") or {}
        if meta.get("source") in ("ccd", "interactive") \
                and meta.get("smiles") == a.smiles:
            return meta          # re-entry: the SMILES came from there
        LOG.info("%s %s: the chemistry is --smiles (it takes priority over "
                 "any CCD definition; the CCD is not consulted).", FLAG, res)
        return {"source": "smiles", "smiles": a.smiles}

    hit = find_ccd(ctx, res, urlopen=urlopen)
    reason = hit.get("why")
    smiles = None
    for attempt in (1, 2):
        if "definition" not in hit:
            break
        try:
            smiles, charge = smiles_from_definition(hit["definition"])
            break
        except Exception as e:  # noqa: BLE001 - ValueError and RDKit errors
            reason = (f"the CCD definition of {res} ({hit['source']}) does "
                      f"not fix the chemistry ({e})")
            LOG.warning("%s %s: %s", FLAG, res, reason)
            if attempt == 2 or hit.get("url"):
                break
            # the copy in the entry mmCIF failed: the component file (with
            # its per-atom charges) is the other source
            nxt = find_ccd(ctx, res, urlopen=urlopen, skip_structure=True)
            if "definition" not in nxt:
                break
            hit = nxt
    if smiles is not None:
        a.smiles = smiles
        LOG.warning(
            "%s %s: no --smiles; the chemistry is the wwPDB CCD "
            "definition of %s (%s%s): SMILES %s, formal charge %+d. The "
            "CCD protonation is that of the IDEAL component (usually the "
            "neutral molecule), NOT necessarily the species at the pH of "
            "this run (%s): check it, and pass --smiles with the species "
            "you want if it differs (--smiles always wins over the CCD).",
            FLAG, res, res, hit["source"],
            f", dated {hit['date']}" if hit.get("date") else "", smiles,
            charge, _ph_text(a))
        return {"source": "ccd", "smiles": smiles,
                "formal_charge": charge, "ccd_code": res,
                "ccd": {k: hit.get(k) for k in
                        ("source", "file", "md5", "date", "url")}}

    # no SMILES and no usable CCD definition: ask, now that it is read
    what = (f"{res} {info['copy']}, {info['n_heavy']} heavy atoms "
            f"({info['heavy_formula']})")
    why = reason or f"{res} has no CCD definition this run could read"
    if _is_interactive():
        print(f"\n{FLAG}: the ligand in the structure is {what}.\n"
              f"  There is no --smiles and {why}.\n"
              "  Type the SMILES of the species to simulate (with its formal "
              "charge and protonation), or press Enter to stop.")
        ans = _input("  SMILES: ").strip()
        if ans:
            from rdkit import Chem
            if Chem.MolFromSmiles(ans) is None:
                raise PreflightError(f"{FLAG} {res}: RDKit could not parse "
                                     f"the SMILES typed ({ans!r}).")
            a.smiles = ans
            LOG.info("%s %s: SMILES typed at the terminal: %s", FLAG, res,
                     ans)
            return {"source": "interactive", "smiles": ans}
    raise PreflightError(
        f"{FLAG}: the ligand in the structure was read: {what}.\n"
        f"  There is no --smiles and {why}, so its chemistry (bond orders, "
        "charge, protonation) is unknown: the coordinates alone do not give "
        "it.\n"
        f"  Add --smiles \"...\" with the species to simulate (its heavy "
        f"atoms must be exactly {info['heavy_formula']}) and run again.")


def _ph_text(a) -> str:
    from .s02_protonate import ph_of
    return f"pH {ph_of(a):.1f}"


# --------------------------------------------------------------------------- #
# Stage 'ligprep': the chemistry on the structure's heavy atoms (F842)         #
# --------------------------------------------------------------------------- #
def _pdb_block(atoms) -> str:
    lines = []
    for i, x in enumerate(atoms, 1):
        nm = f"{x.name:<4}"[:4] if len(x.name) >= 4 else f" {x.name:<3}"
        lines.append(f"HETATM{i:5d} {nm} LIG A   1    {x.x:8.3f}{x.y:8.3f}"
                     f"{x.z:8.3f}  1.00  0.00          {_element(x):>2}")
    return "\n".join(lines) + "\nEND\n"


#: cap of template->structure mappings enumerated (operational, not
#: scientific: beyond it the remaining symmetric copies are not scored)
MAX_MATCHES = 10000


def _skeleton_copy(m):
    """`m` as a bare graph: every bond single, no charges, no aromatic flags,
    no H. Matching on it sees only elements and connectivity."""
    from rdkit import Chem
    rw = Chem.RWMol(m)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    sk = rw.GetMol()
    sk.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(sk)
    return sk


def _assign_from_template(tpl, raw, atoms, res, smiles):
    """Bond orders, formal charges and H counts of the template `tpl` on the
    structure's heavy atoms `raw` (same indices as `atoms`).

    Where the molecular graph is symmetric (the two O of a COOH, the two N
    of a neutral amidine) several mappings put the same H on different
    atoms: chemically different species (tautomer-like). Mappings that only
    move charges or double bonds with the H fixed (a carboxylate, an
    amidinium) are resonance forms of one species and are not a choice. The
    geometry decides: the mapping that minimises sum(bond order x bond
    length) is kept, i.e. the higher orders go on the shorter bonds
    (rearrangement inequality; no parameter). A real choice (different H
    placements) is warned and returned, never silent.

    Returns (mol, match tpl->mol index, symmetric record or None)."""
    from rdkit import Chem
    sk_t, sk_r = _skeleton_copy(tpl), _skeleton_copy(raw)
    matches = sk_r.GetSubstructMatches(sk_t, uniquify=False,
                                       maxMatches=MAX_MATCHES)
    if not matches:
        raise StageError(
            f"{FLAG} {res}: the connectivity of the structure does not "
            f"match the chemistry ({smiles}).\n"
            "  Same formula, different molecule (an isomer), or a bad "
            "geometry. Check the SMILES against the ligand in the file.")
    conf = raw.GetConformer()

    def length(i, j):
        return (conf.GetAtomPosition(i) - conf.GetAtomPosition(j)).Length()

    best: dict = {}
    for m in matches:
        key_a = [0] * raw.GetNumAtoms()
        for ti, ri in enumerate(m):
            key_a[ri] = tpl.GetAtomWithIdx(ti).GetTotalNumHs()
        score = sum(b.GetBondTypeAsDouble()
                    * length(m[b.GetBeginAtomIdx()], m[b.GetEndAtomIdx()])
                    for b in tpl.GetBonds())
        key = tuple(key_a)
        if key not in best or score < best[key][0]:
            best[key] = (score, m)
    ranked = sorted(best.items(), key=lambda kv: kv[1][0])
    (key, (score, match)) = ranked[0]

    tk = Chem.Mol(tpl)
    Chem.Kekulize(tk, clearAromaticFlags=True)
    rw = Chem.RWMol(raw)
    for b in tk.GetBonds():
        rb = rw.GetBondBetweenAtoms(match[b.GetBeginAtomIdx()],
                                    match[b.GetEndAtomIdx()])
        rb.SetBondType(b.GetBondType())
        rb.SetIsAromatic(False)
    for ti, ri in enumerate(match):
        ta, ra = tpl.GetAtomWithIdx(ti), rw.GetAtomWithIdx(ri)
        ra.SetFormalCharge(ta.GetFormalCharge())
        ra.SetNumExplicitHs(ta.GetTotalNumHs())
        ra.SetNoImplicit(True)
        ra.SetIsAromatic(False)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001 - RDKit raises several types
        raise StageError(
            f"{FLAG} {res}: the chemistry ({smiles}) could not be put on the "
            f"structure's atoms: {e}") from e

    symmetric = None
    if len(ranked) > 1:
        diff = sorted({i for other, _v in ranked[1:]
                       for i in range(len(atoms)) if key[i] != other[i]})
        where = [atoms[i].name for i in diff]
        h_on = [f"{atoms[i].name}:{key[i]}H" for i in diff]
        symmetric = {"alternatives": len(ranked), "differs_at": where,
                     "kept_h": h_on,
                     "chosen_by": "higher bond orders on the shorter bonds"}
        LOG.warning(
            "%s %s: the chemistry fits the structure's atoms in %d "
            "chemically different ways: the same H can go on symmetric atoms "
            "(%s). Kept the one with the higher bond orders on the shorter "
            "bonds (H: %s). The structure's geometry decided it; if the H "
            "must be on the other atom, the starting pose has another donor/"
            "acceptor pattern: check it.",
            FLAG, res, len(ranked), ", ".join(where),
            ", ".join(h_on) or "-")
    return mol, match, symmetric


def build_pose(smiles: str, atoms: list, res: str = "LIG") -> dict:
    """Put the chemistry of `smiles` on the heavy atoms `atoms` (pdbio.Atom,
    no H) of the structure.

    Returns {"mol" (RDKit, with H, the structure's heavy coordinates, atoms
    in the order of `atoms` then the H), "smiles" (effective: the input one
    plus the stereo the structure fixes for what it left unspecified),
    "adopted" (what was taken from the structure), "max_heavy_dev" (A),
    "n_h", "formal_charge"}. Aborts if the heavy atoms are not exactly
    those of the SMILES."""
    from rdkit import Chem

    template = Chem.MolFromSmiles(smiles)
    if template is None:
        raise StageError(f"RDKit could not parse the SMILES "
                         f"{smiles!r}.")
    tpl = Chem.RemoveHs(template)
    raw = Chem.MolFromPDBBlock(_pdb_block(atoms), removeHs=False,
                               sanitize=False, proximityBonding=True)
    if raw is None:
        raise StageError(f"RDKit could not read the heavy atoms of "
                         f"{res} from the structure.")
    f_tpl = heavy_formula(x.GetSymbol() for x in tpl.GetAtoms())
    f_raw = heavy_formula(x.GetSymbol() for x in raw.GetAtoms())
    if f_tpl != f_raw:
        raise StageError(
            f"{FLAG} {res}: the heavy atoms of the structure "
            f"({raw.GetNumAtoms()}: {f_raw}) are not those of the chemistry "
            f"({tpl.GetNumAtoms()}: {f_tpl}, from {smiles}).\n"
            "  Either the structure is missing atoms (unresolved density), "
            "or the SMILES/CCD is another molecule (a docking output often "
            f"names any ligand {', '.join(GENERIC_RESNAMES[:4])}..., and "
            "some of those names are other CCD components). Fix the "
            "structure or pass the right --smiles.")
    if raw.GetNumBonds() != tpl.GetNumBonds():
        raise StageError(
            f"{FLAG} {res}: same atoms ({f_raw}) but the "
            f"structure's geometry gives {raw.GetNumBonds()} bonds and the "
            f"chemistry {tpl.GetNumBonds()}. Either it is another isomer or "
            "the coordinates have a distorted contact (atoms closer than a "
            "bond, or a bond stretched apart). Check the ligand in the file.")
    mol, match, symmetric = _assign_from_template(tpl, raw, atoms, res,
                                                  smiles)
    if Chem.GetFormalCharge(mol) != Chem.GetFormalCharge(tpl):
        raise StageError(f"{FLAG} {res}: the formal charge did not "
                         "carry over from the chemistry.")
    # stereo: what the HEAVY atoms of the structure fix, against what the
    # chemistry asked for. Perceived before adding the H: their positions
    # are RDKit's, not the structure's, and must decide nothing (a C=N-H
    # would otherwise get an E/Z from where AddHs happened to put the H).
    Chem.AssignStereochemistryFrom3D(mol)
    molH = Chem.AddHs(mol, addCoords=True)
    Chem.AssignStereochemistry(tpl, cleanIt=True, force=True,
                               flagPossibleStereoCenters=True)
    asked = dict(Chem.FindMolChiralCenters(
        tpl, includeUnassigned=True, useLegacyImplementation=False))
    got = dict(Chem.FindMolChiralCenters(
        mol, includeUnassigned=True, useLegacyImplementation=False))
    adopted, wrong = [], []
    for ti, cip in asked.items():
        real = got.get(match[ti], "?")
        name = atoms[match[ti]].name
        if cip == "?":
            adopted.append(f"{name} {real}")
        elif real != cip:
            wrong.append(f"{name}: the chemistry says {cip}, the structure "
                         f"{real}")
    ez = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)
    tpl_cip = Chem.Mol(tpl)
    Chem.AssignStereochemistry(tpl_cip, cleanIt=True, force=True)
    for b in tpl_cip.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE:
            continue
        i, j = match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()]
        mb = mol.GetBondBetweenAtoms(i, j)
        if mb is None:
            continue
        lab = {Chem.BondStereo.STEREOE: "E",
               Chem.BondStereo.STEREOZ: "Z"}
        names = f"{atoms[i].name}={atoms[j].name}"
        if b.GetStereo() in ez:
            if mb.GetStereo() != b.GetStereo():
                wrong.append(f"{names}: the chemistry says "
                             f"{lab[b.GetStereo()]}, the structure "
                             f"{lab.get(mb.GetStereo(), '?')}")
        elif mb.GetStereo() in ez:
            adopted.append(f"{names} {lab[mb.GetStereo()]}")
    if wrong:
        raise StageError(
            f"{FLAG} {res}: the structure is ANOTHER stereoisomer "
            f"than the chemistry ({'; '.join(wrong)}). The pose of the file "
            "cannot be that molecule: fix the stereo in --smiles (or check "
            "the structure).")
    eff = Chem.MolToSmiles(mol)
    if Chem.MolToInchiKey(Chem.MolFromSmiles(eff))[:14] != \
            Chem.MolToInchiKey(tpl)[:14]:
        raise StageError(f"{FLAG} {res}: internal check failed "
                         "(the effective SMILES is another constitution).")

    # the heavy coordinates are the structure's, exactly
    conf = molH.GetConformer()
    dev = 0.0
    for i, x in enumerate(atoms):
        pos = conf.GetAtomPosition(i)
        dev = max(dev, abs(pos.x - x.x), abs(pos.y - x.y), abs(pos.z - x.z))
    # POSE_TOL_A: the PDB format writes coordinates with 3 decimals
    if dev > POSE_TOL_A:
        raise StageError(f"{FLAG} {res}: the heavy atoms moved "
                         f"{dev:.4f} A while adding the hydrogens.")
    return {"mol": molH, "smiles": eff, "adopted": adopted,
            "max_heavy_dev": dev,
            "n_h": molH.GetNumAtoms() - mol.GetNumAtoms(),
            "formal_charge": Chem.GetFormalCharge(molH),
            "symmetric_choice": symmetric}


#: SDF tag where `write_pose` keeps the names the heavy atoms have in the
#: input structure. An SDF has no atom-name column, and those names are what
#: lets 'placepose' check the written pose against lig_struct_raw.pdb atom by
#: atom, by identity, instead of by proximity (F843, item 7 of the review).
POSE_NAMES_TAG = "molechestra_structure_atom_names"


def pose_heavy_names(mol) -> list[str] | None:
    """Names of the heavy atoms of `mol` in the input structure, in the order
    of the molecule: the tag `write_pose` wrote, or the PDB info the molecule
    still carries in memory (`build_pose` builds it from a PDB block). None
    if neither is complete: 'placepose' then pairs by order and says so."""
    n_heavy = sum(1 for at in mol.GetAtoms() if at.GetAtomicNum() > 1)
    if mol.HasProp(POSE_NAMES_TAG):
        names = mol.GetProp(POSE_NAMES_TAG).split()
    else:
        names = []
        for at in mol.GetAtoms():
            if at.GetAtomicNum() <= 1:
                continue
            info = at.GetPDBResidueInfo()
            names.append(info.GetName().strip() if info is not None else "")
    if len(names) != n_heavy or not all(names):
        return None
    return names


def write_pose(mol, sdf: Path) -> None:
    from rdkit import Chem
    out = Chem.Mol(mol)
    names = pose_heavy_names(out)
    if names:
        out.SetProp(POSE_NAMES_TAG, " ".join(names))
    w = Chem.SDWriter(str(sdf))
    w.write(out)
    w.close()


def load_pose(sdf: Path):
    from rdkit import Chem
    m = next(iter(Chem.SDMolSupplier(str(sdf), removeHs=False)), None)
    if m is None:
        raise StageError(f"[placepose] RDKit could not read {Path(sdf).name}")
    return m


def heavy_dev_vs_structure(pairs) -> dict:
    """How far the written pose is from the structure, ATOM BY ATOM.

    `pairs` is, for every heavy atom of lig_struct_raw.pdb, the triple
    (atom of the file, element written, coordinates written), paired by
    identity (the atom's name) and never by proximity: a pose whose atoms
    are exchanged among themselves is the SAME point cloud, so a nearest
    neighbour pairing, or an RMSD over the cloud, sees nothing, while the
    molecule written through those points has bonds that do not exist
    (F843, item 7 of the review). The RMSD also divides by the number of
    atoms, so one atom in the wrong place is diluted by the rest.

    Returns {"max_dev", "worst", "rmsd", "n", "wrong_element", "off"}, in A.
    """
    import math
    sq, off, wrong = [], [], []
    for x, el, xyz in pairs:
        if _element(x).strip().upper() != (el or "").strip().upper():
            wrong.append((x.name, _element(x), el))
        d = math.dist((x.x, x.y, x.z), tuple(xyz))
        sq.append(d * d)
        off.append((x.name, d))
    worst = max(off, key=lambda t: t[1]) if off else ("-", 0.0)
    return {"max_dev": worst[1], "worst": worst[0], "n": len(off),
            "rmsd": math.sqrt(sum(sq) / len(sq)) if sq else 0.0,
            "wrong_element": wrong,
            "off": sorted(off, key=lambda t: -t[1])}
