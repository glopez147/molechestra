"""Stage 3 - Prepare the ligand for docking from a SMILES (spec §5.3).

  RDKit: MolFromSmiles -> AddHs -> ETKDGv3 (seed 42) -> MMFFOptimize
  Meeko:  mk_prepare_ligand.py -i lig.sdf -o lig.pdbqt

CENTRAL GOTCHA (spec §5.3/§11): ALWAYS build the docking ligand FROM the SMILES
with the right charge/protonation (the REACTIVE species; here the iminium +1).
Do NOT derive it from a geometry PDB (RDKit/OpenBabel mis-perceive the state).
The formal charge of the SMILES must match antechamber's -nc (stage 6).

It also writes lig_ref.pdb (3D with H, unique atom names), which stage 6
(param) uses as the reference geometry for antechamber.

GEOMETRY LIBRARY: the SMILES -> 3D conversion is deterministic (fixed seed) but
it is not free, and above all it fixes the ATOM NAMES that every later stage
drags along. That is why the result is saved in the library under the InChIKey
of the molecule and reused: the same ligand in another system comes in with the
same geometry and the same names, without running RDKit or meeko again. It is
switched off with --no-struct-cache and redone with --refresh-struct. It is the
counterpart, for the geometry, of what the 'param' stage already does with the
parameters (mol2/frcmod/lib).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

from .context import Ctx
from .errors import PreflightError, StageError
from .paramcache import EMBED_SEED, ParamLibrary
from .preflight import has_content
from .s02_protonate import DEFAULT_PH, ph_of
from .shell import run

LOG = logging.getLogger("molechestra")


def ligprep(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    from . import lig_in_str
    # F840: with the pose in the structure, the SMILES is put on its heavy
    # atoms first (it aborts here if they do not match) and the effective
    # SMILES (with the stereo the structure fixes) is the one built below
    pose = _pose_from_structure(ctx) if lig_in_str.active(ctx) else None
    if pose is None and not getattr(a, "smiles", None):
        raise PreflightError("ligprep requires --smiles \"...\" (the reactive "
                             "species, with its formal charge).")
    from . import multilig
    multilig.check_main_resname(a)          # F366, before anything is built
    smiles = pose["smiles"] if pose else a.smiles
    seed = a.seed if a.seed is not None else EMBED_SEED

    # the warning comes BEFORE anything is converted: if the SMILES is the wrong
    # species, everything that follows (docking, charges, MD) is done on the
    # wrong molecule
    if not getattr(a, "no_check_protonation", False):
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        report_protonation(smiles, ph_of(a),
                           Chem.GetFormalCharge(mol) if mol is not None else 0)

    # --extra-ligand: the OTHER molecules of the set, each with its own files.
    # It runs before the main one so that a bad SMILES or a bad resname aborts
    # before spending anything (multilig.py).
    _build_extra_ligands(ctx, seed)

    lib, key, key_meta = _structure_library(ctx, smiles, seed)
    # F840: without docking there is no PDBQT to write (nor meeko to need)
    pdbqt = None if pose else p.lig_pdbqt

    # ---- library: have we converted this molecule before? ---- #
    if lib and key and not getattr(a, "refresh_struct", False):
        entry = lib.find_structure(key)
        if entry:
            lib.restore_structure(entry, sdf=p.lig_sdf, ref_pdb=p.lig_ref_pdb,
                                  pdbqt=p.lig_pdbqt)
            if pose:
                p.lig_pdbqt.unlink(missing_ok=True)   # F840: no docking
            n_atoms = entry.meta.get("n_atoms", 0)
            formal_charge = _apply_charge_override(
                entry.meta.get("formal_charge", 0), a)
            LOG.info("ligprep: geometry REUSED from the library (%s)",
                     entry.dir)
            LOG.info("ligprep: generated on %s | formal charge = %+d | atoms "
                     "(with H) = %d | RDKit/meeko are not run again. To "
                     "regenerate: --refresh-struct",
                     entry.meta.get("stored_at", "?"), formal_charge, n_atoms)
            saved = entry.meta.get("smiles")
            if saved and saved != smiles:
                LOG.info("ligprep: the saved SMILES is written differently (%s) "
                         "but it is the same molecule (same InChIKey), so the "
                         "geometry and the atom names are the same.", saved)
            _record(ctx, smiles=smiles, formal_charge=formal_charge,
                    n_atoms=n_atoms, seed=seed, key=key,
                    reused_from=str(entry.dir), pose=pose)
            return

    # ---- the real conversion ---- #
    info = build_3d(smiles, seed, sdf=p.lig_sdf, ref_pdb=p.lig_ref_pdb,
                    pdbqt=pdbqt)
    formal_charge = _apply_charge_override(info["formal_charge"], a)

    # ---- save it so it never has to be repeated ---- #
    stored = None
    if lib and key and pdbqt is None:
        LOG.info("ligprep: the geometry is not stored in the library (an "
                 "entry carries the docking PDBQT, and with --lig-in-str none "
                 "is written).")
    elif lib and key:
        meta = dict(key_meta)
        meta.update({"n_atoms": info["n_atoms"],
                     "atom_names": info["atom_names"]})
        try:
            stored = lib.store_structure(key, meta, sdf=p.lig_sdf,
                                         ref_pdb=p.lig_ref_pdb,
                                         pdbqt=p.lig_pdbqt)
        except StageError as e:
            LOG.warning("ligprep: could not save the geometry in the library "
                        "(%s). The one of this run is still valid.", e)

    _record(ctx, smiles=smiles, formal_charge=formal_charge,
            n_atoms=info["n_atoms"], seed=seed, key=key, reused_from=None,
            stored_in=str(stored.dir) if stored else None, pose=pose)


def _pose_from_structure(ctx: Ctx) -> dict:
    """F840/F842: the chemistry (--smiles, or what 'separate' resolved from
    the CCD or asked for) on the heavy atoms of the ligand of the structure.
    Writes lig_struct.sdf (the pose 'placepose' uses) and returns the record
    for state.json, with the effective SMILES under "smiles"."""
    from . import lig_in_str, pdbio
    from .preflight import check_files
    a = ctx.args
    p = ctx.paths
    meta = ctx.state.data.get("meta") or {}
    chem = meta.get("ligand_chemistry") or {}
    smiles = getattr(a, "smiles", None) or chem.get("smiles")
    res = lig_in_str.resname(a) or meta.get("lig_in_str")
    check_files([(p.lig_struct_raw, "lig_struct_raw.pdb (output of "
                                    "'separate' with --lig-in-str)")])
    if not smiles:
        raise PreflightError(
            f"ligprep: {lig_in_str.FLAG} {res} without a chemistry: pass "
            "--smiles, or run 'separate' first (it takes the CCD definition "
            "or asks for the SMILES).")
    source = chem.get("source") if chem.get("smiles") == smiles else "smiles"
    atoms = list(pdbio.iter_atoms(p.lig_struct_raw))
    built = lig_in_str.build_pose(smiles, atoms, res)
    if built["adopted"]:
        LOG.warning(
            "ligprep: %s %s: the chemistry left stereo unspecified and the "
            "structure fixes it: %s. The SMILES used from here on is %s.",
            lig_in_str.FLAG, res, "; ".join(built["adopted"]),
            built["smiles"])
    lig_in_str.write_pose(built["mol"], p.lig_struct_sdf)
    sep = (ctx.state.data.get("stages", {}).get("separate") or {}).get(
        "extra", {}).get("lig_in_str") or {}
    LOG.info("ligprep: pose from the structure -> %s (%s %s, %d heavy atoms "
             "at the structure's coordinates, max deviation %.4f A; %d H "
             "rebuilt from the chemistry)", p.lig_struct_sdf.name, res,
             sep.get("copy", "?"), len(atoms), built["max_heavy_dev"],
             built["n_h"])
    return {"smiles": built["smiles"], "smiles_input": smiles,
            "chemistry_source": source, "resname": res,
            "copy": sep.get("copy"), "raw_md5": lig_in_str.md5(
                p.lig_struct_raw),
            "sdf": p.lig_struct_sdf.name,
            "sdf_md5": lig_in_str.md5(p.lig_struct_sdf),
            "n_heavy": len(atoms), "n_h_rebuilt": built["n_h"],
            "max_heavy_dev_A": round(built["max_heavy_dev"], 6),
            "stereo_from_structure": built["adopted"],
            "symmetric_choice": built["symmetric_choice"],
            "formal_charge": built["formal_charge"]}


# --------------------------------------------------------------------------- #
# SMILES -> 3D                                                                 #
# --------------------------------------------------------------------------- #
def _build_extra_ligands(ctx: Ctx, seed: int) -> list[dict]:
    """--extra-ligand: SMILES -> 3D for each of the OTHER ligands of the set.

    Exactly the same recipe as the main one (ETKDGv3 with the same seed, MMFF,
    meeko), so that nothing depends on which of them is "the" ligand. The
    geometry library is not used here on purpose: it is keyed by the ligand of
    the system, and a second ligand would collide with it.
    """
    from . import multilig
    extras = multilig.of_run(ctx)
    if not extras:
        return []
    p = ctx.paths
    LOG.warning(
        "ligprep: --extra-ligand -> %d EXTRA ligand(s) besides --smiles: %s. "
        "They are docked TOGETHER in the same box and Vina scores the SET, "
        "not each one (multilig.py).", len(extras), multilig.describe(extras))
    out: list[dict] = []
    for smiles, resname in extras:
        info = build_3d(smiles, seed,
                        sdf=p.extra_lig_sdf(resname),
                        ref_pdb=p.extra_lig_ref_pdb(resname),
                        pdbqt=p.extra_lig_pdbqt(resname))
        LOG.info("ligprep: extra ligand %s (%s) -> %s (%d atoms, charge %+d)",
                 resname, smiles, p.extra_lig_pdbqt(resname).name,
                 info["n_atoms"], info["formal_charge"])
        out.append({"resname": resname, "smiles": smiles,
                    "formal_charge": info["formal_charge"],
                    "n_atoms": info["n_atoms"]})
    ctx.state.set_meta(extra_ligands=out)
    return out


def build_3d(smiles: str, seed: int, *, sdf: Path, ref_pdb: Path,
             pdbqt: Path | None) -> dict:
    """Convert a SMILES into a 3D conformer and write the three files the later
    stages consume: the SDF (meeko), the reference PDB (antechamber, stage
    'param') and the PDBQT (Vina, stage 'dock').

    Returns {'formal_charge', 'n_atoms', 'atom_names', 'stereo'}.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise StageError(f"[ligprep] RDKit could not parse the SMILES: {smiles!r}")
    formal_charge = Chem.GetFormalCharge(m)
    m = Chem.AddHs(m)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(m, params) != 0:
        # retry with random coords (difficult molecules)
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(m, params) != 0:
            raise StageError("[ligprep] ETKDGv3 could not embed the molecule. "
                             "Check the SMILES.")
    if AllChem.MMFFOptimizeMolecule(m) != 0:
        LOG.warning("ligprep: MMFFOptimize did not fully converge (carrying "
                    "on).")

    n_atoms = m.GetNumAtoms()
    LOG.info("ligprep: SMILES ok | formal charge = %+d | atoms (with H) = %d | "
             "seed = %d", formal_charge, n_atoms, seed)

    # the stereochemistry is checked ON the generated geometry: a centre left
    # unspecified in the SMILES is resolved by ETKDG, and that has to be known
    stereo = report_stereo(smiles, m)

    names = _assign_unique_names(m)

    # SDF for meeko
    w = Chem.SDWriter(str(sdf))
    w.write(m)
    w.close()

    # lig_ref.pdb (3D with H, unique names) for antechamber (stage 6).
    # flavor=8 -> do NOT encode the bond order by repeating the CONECT (which is
    # what the classic PDB does). antechamber reads each repetition as an extra
    # SINGLE bond, does not perceive the double ones and types the whole
    # molecule as sp3 (an indole comes out 'c3'/'n3' instead of 'ca'/'na'):
    # wrong parameters without any warning. With a plain CONECT, antechamber
    # perceives the bond orders from the geometry, which is its normal route.
    Chem.MolToPDBFile(m, str(ref_pdb), flavor=8)
    LOG.info("ligprep: %s (SDF) and %s (ref for param) written",
             Path(sdf).name, Path(ref_pdb).name)

    # Meeko -> pdbqt (only for docking: F840 passes None)
    if pdbqt is not None:
        run(["mk_prepare_ligand.py", "-i", str(sdf), "-o", str(pdbqt)],
            stage="ligprep", tag="meeko")
        if not has_content(pdbqt):
            raise StageError("[ligprep] meeko did not generate lig.pdbqt")

    return {"formal_charge": formal_charge, "n_atoms": n_atoms,
            "atom_names": names, "stereo": stereo}


def _assign_unique_names(mol) -> list[str]:
    """Assign unique atom names (ELEMENT+index, e.g. C1,C2,N1,H1...) required by
    antechamber (stage 6). They are stored in the PDBResidueInfo."""
    from rdkit import Chem
    counters: dict[str, int] = {}
    names: list[str] = []
    for atom in mol.GetAtoms():
        elem = atom.GetSymbol().upper()
        counters[elem] = counters.get(elem, 0) + 1
        name = f"{elem}{counters[elem]}"
        names.append(name)
        # PDB name aligned to 4 chars, as the writer expects
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f"{name:<4}"[:4] if len(name) >= 4 else f" {name:<3}")
        info.SetResidueName("LIG")
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
    return names


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _structure_library(ctx: Ctx, smiles: str, seed: int):
    """(library, key, meta) or (None, None, meta) if the cache is switched off.

    --no-param-cache switches off the WHOLE library (parameters and
    geometries); --no-struct-cache switches off only the geometries."""
    a = ctx.args
    if getattr(a, "no_struct_cache", False) or getattr(a, "no_param_cache", False):
        return None, None, {}
    key, meta = ParamLibrary.structure_key(smiles=smiles, seed=seed)
    if key is None:
        LOG.info("ligprep: no InChIKey for this SMILES; the geometry is not "
                 "saved in the library (it is generated all the same).")
        return None, None, meta
    try:
        return ParamLibrary(getattr(a, "params_dir", None)), key, meta
    except (PreflightError, StageError, OSError) as e:
        LOG.warning("ligprep: no geometry library (%s)", e)
        return None, None, meta


def _apply_charge_override(formal_charge: int, a) -> int:
    """--charge: confirms the charge of the SMILES (default = the one read from
    the SMILES).

    The atoms and the H come from the SMILES, so another charge does not
    correspond to the molecule being parameterised (F109: with 'CCO --charge 2'
    antechamber was charging an ethanol dication). It aborts here; it used to
    warn and store the forced charge, which disabled the guard of 'param'."""
    if a.charge in (None, "auto"):
        return formal_charge
    try:
        forced = int(a.charge)
    except (TypeError, ValueError):
        raise PreflightError("--charge must be an integer or 'auto'")
    if forced != formal_charge:
        raise PreflightError(
            f"[ligprep] --charge={forced} does not match the formal charge of "
            f"the SMILES ({formal_charge:+d}). The charge comes from the atoms "
            "and the H of the SMILES: for another species (another "
            "protonation) fix the SMILES, or drop --charge.")
    return forced


def _record(ctx: Ctx, *, smiles, formal_charge, n_atoms, seed, key,
            reused_from=None, stored_in=None, pose=None) -> None:
    p = ctx.paths
    ctx.state.record("ligprep",
                     inputs=[p.lig_struct_raw] if pose else None,
                     outputs=[p.lig_sdf, p.lig_ref_pdb,
                              *([p.lig_struct_sdf] if pose
                                else [p.lig_pdbqt])],
                     extra={"smiles": smiles, "formal_charge": formal_charge,
                            "n_atoms": n_atoms, "seed": seed,
                            "struct_key": key, "reused_from": reused_from,
                            "stored_in": stored_in,
                            # F840: the pose comes from the input structure
                            "pose_from_structure": pose})
    ctx.state.set_meta(ligand_formal_charge=formal_charge, ligand_smiles=smiles,
                       struct_key=key, struct_reused=bool(reused_from))


# --------------------------------------------------------------------------- #
# SMILES checks: protonation and stereochemistry                               #
# --------------------------------------------------------------------------- #
#: Where the typical pKa values come from (F550). The compilation is
#: "pKa Data Compiled by R. Williams" (W. P. Jencks and F. H. Westheimer;
#: ACS Organic Division, updated 4/7/2022,
#: organicchemistrydata.org/hansreich/resources/pka/), cited as WILLIAMS
#: with its page; each value keeps the primary reference the compilation gives.
_WILLIAMS = "Williams pKa compilation (ACS Org. Div., 2022)"

#: Half-width of the "both states populated" band, in pH units. It is a
#: declared convention, not a measured parameter: by Henderson-Hasselbalch,
#: at |pH - pKa| = 1 the minor form is 1/11 (9 %) of the group; closer than
#: that, neither form can be called wrong. The message prints the computed
#: populations, so the user sees the real split.
NEAR_PKA = 1.0


class IonisableGroup(NamedTuple):
    """One ionisable group: its forms, from most to least protonated.

    forms: (SMARTS, description, how it is written). The atom mapped `:1` in
    the SMARTS (or the first atom) is the anchor: one group = one anchor.
    pkas:  the pKa between consecutive forms, ascending (len(forms) - 1).
    source: the model compound, its pKa and where the value comes from.
    """
    name: str
    forms: tuple
    pkas: tuple
    source: str


class ProtonationFinding(NamedTuple):
    what: str        # the group and the form the SMILES has
    advice: str      # what it should be / why both forms count
    mixed: bool      # True: pKa within NEAR_PKA of the pH, both forms populated


_AMINE_N = "!$(NC=[O,S,N]);!$(N[a]);!$(N[!#6])"
_GUA_N = "!$(N[CX3]=[O,S]);!$(NS(=O)=O);!$(NC#N)"

#: Groups whose ionisation state people get wrong when they copy a SMILES from
#: PubChem. It is NOT a pKa predictor: each group carries the pKa of a simple
#: model compound, and substituents can move the real pKa of a given ligand
#: by several units (e.g. morpholine 8.36 against piperidine 11.22, WILLIAMS
#: p. 15). The check only catches the gross mistake of docking and
#: parameterising a species that barely exists at the pH of the run.
IONISABLE_GROUPS = (
    IonisableGroup(
        "carboxylic acid",
        (("[CX3:1](=O)[OX2H1]", "un-ionised carboxylic acid", "C(=O)O"),
         ("[CX3:1](=O)[OX1-]", "carboxylate", "C(=O)[O-]")),
        (4.76,),
        "acetic acid, pKa 4.76 (Dippy, Hughes & Rozanski (1959) J. Chem. Soc. "
        f"2492; {_WILLIAMS}, p. 4)"),
    IonisableGroup(
        "sulfonic acid",
        # C-bonded S only: sulfate esters and sulfamic acid are other groups
        # with other pKa values, and none is cited here
        (("[SX4:1](=O)(=O)([#6])[OX2H1]", "un-ionised sulfonic acid",
          "S(=O)(=O)O"),
         ("[SX4:1](=O)(=O)([#6])[OX1-]", "sulfonate", "S(=O)(=O)[O-]")),
        (-1.9,),
        "methanesulfonic acid, pKa -1.9 (Guthrie (1978) Can. J. Chem. 56, 2342, "
        "doi:10.1139/v78-385)"),
    IonisableGroup(
        "inorganic phosphate",
        (("[PX4:1](=O)([OX2H1])([OX2H1])[OX2H1]", "phosphoric acid",
          "OP(=O)(O)O"),
         ("[PX4:1](=O)([OX2H1])([OX2H1])[OX1-]", "dihydrogen phosphate",
          "OP(=O)(O)[O-]"),
         ("[PX4:1](=O)([OX2H1])([OX1-])[OX1-]", "hydrogen phosphate",
          "OP(=O)([O-])[O-]"),
         ("[PX4:1](=O)([OX1-])([OX1-])[OX1-]", "phosphate trianion",
          "[O-]P(=O)([O-])[O-]")),
        (1.97, 6.82, 12.5),
        "phosphoric acid, pKa 1.97 / 6.82 / 12.5 (Kumler & Eiler (1943) J. "
        f"Am. Chem. Soc. 65, 2355; {_WILLIAMS}, p. 3)"),
    IonisableGroup(
        # a phosphate whose fourth O is bonded to something other than H
        # (monoester, also the terminal phosphate of an anhydride)
        "phosphate monoester",
        (("[PX4:1](=O)([OX2;H0])([OX2H1])[OX2H1]", "un-ionised phosphate",
          "P(=O)(O)O"),
         ("[PX4:1](=O)([OX2;H0])([OX2H1])[OX1-]", "phosphate monoanion",
          "P(=O)(O)[O-]"),
         ("[PX4:1](=O)([OX2;H0])([OX1-])[OX1-]", "phosphate dianion",
          "P(=O)([O-])[O-]")),
        (1.54, 6.31),
        "methyl phosphate, pKa 1.54 / 6.31 (Kumler & Eiler (1943) J. Am. Chem. "
        f"Soc. 65, 2355; {_WILLIAMS}, p. 3)"),
    IonisableGroup(
        "phosphonic acid",
        (("[PX4:1](=O)([#6])([OX2H1])[OX2H1]", "un-ionised phosphonic acid",
          "P(=O)(O)O"),
         ("[PX4:1](=O)([#6])([OX2H1])[OX1-]", "phosphonate monoanion",
          "P(=O)(O)[O-]"),
         ("[PX4:1](=O)([#6])([OX1-])[OX1-]", "phosphonate dianion",
          "P(=O)([O-])[O-]")),
        (2.35, 7.1),
        "methylphosphonic acid, pKa 2.35 / 7.1 (Brown et al. (1955), in Braude "
        "& Nachod, Determination of Organic Structures by Physical Methods; "
        f"{_WILLIAMS}, p. 4)"),
    IonisableGroup(
        "aliphatic primary amine",
        (("[NX4+;H3:1][CX4]","protonated aliphatic primary amine",
          "[NH3+]"),
         (f"[NX3;H2;{_AMINE_N}:1][CX4]", "neutral aliphatic primary amine",
          "N")),
        (10.62,),
        "methylamine, pKa 10.62 (Hall (1957) J. Am. Chem. Soc. 79, 5441; "
        f"{_WILLIAMS}, p. 14)"),
    IonisableGroup(
        "aliphatic secondary amine",
        (("[NX4+;H2:1]([CX4])[CX4]", "protonated aliphatic secondary amine",
          "[NH2+]"),
         (f"[NX3;H1;{_AMINE_N}:1]([CX4])[CX4]",
          "neutral aliphatic secondary amine", "N")),
        (10.64,),
        "dimethylamine, pKa 10.64 (Hall (1957) J. Am. Chem. Soc. 79, 5441; "
        f"{_WILLIAMS}, p. 14)"),
    IonisableGroup(
        "aliphatic tertiary amine",
        (("[NX4+;H1:1]([CX4])([CX4])[CX4]",
          "protonated aliphatic tertiary amine", "[NH+]"),
         (f"[NX3;H0;{_AMINE_N}:1]([CX4])([CX4])[CX4]",
          "neutral aliphatic tertiary amine", "N")),
        (9.76,),
        "trimethylamine, pKa 9.76 (Hall (1957) J. Am. Chem. Soc. 79, 5441; "
        f"{_WILLIAMS}, p. 15)"),
    IonisableGroup(
        # acyl-, sulfonyl- and cyano-guanidines are left out: they are far
        # weaker bases than guanidine and there is no model pKa cited here
        "guanidine",
        ((f"[NX3;{_GUA_N}][CX3:1](=[NX3+;{_GUA_N}])[NX3;{_GUA_N}]",
          "guanidinium", "NC(=[NH2+])N"),
         (f"[NX3;{_GUA_N}][CX3:1](=[NX2;{_GUA_N}])[NX3;{_GUA_N}]",
          "neutral guanidine", "NC(=N)N")),
        (13.6,),
        "guanidine, pKa 13.6 (Hall & Sprinkle (1932) J. Am. Chem. Soc. 54, "
        "3469, as quoted by Fitch et al. (2015) Protein Sci. 24, 752)"),
)


def _anchor_count(mol, smarts: str) -> int:
    """How many distinct groups match: matches counted by their anchor atom."""
    from rdkit import Chem

    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:                                       # pragma: no cover
        raise ValueError(f"bad SMARTS in IONISABLE_GROUPS: {smarts}")
    idx = next((a.GetIdx() for a in pattern.GetAtoms()
                if a.GetAtomMapNum() == 1), 0)
    return len({match[idx] for match in mol.GetSubstructMatches(pattern)})


def form_populations(pkas, ph: float) -> list[float]:
    """Henderson-Hasselbalch fractions of each form (most protonated first)
    for successive macroscopic pKa values."""
    logs = [0.0]
    for pk in pkas:
        logs.append(logs[-1] + (ph - pk))
    top = max(logs)
    w = [10 ** (x - top) for x in logs]
    s = sum(w)
    return [x / s for x in w]


def _pct(x: float) -> str:
    if x > 0.999:
        return ">99.9 %"
    if x >= 0.99:
        return f"{100 * x:.1f} %"
    return f"{100 * x:.0f} %" if x >= 0.01 else f"{100 * x:.1g} %"


def check_protonation(smiles: str, ph: float = DEFAULT_PH
                      ) -> list[ProtonationFinding]:
    """Groups of the SMILES whose written form is not what dominates at `ph`.

    For each group of IONISABLE_GROUPS present in the SMILES, the populations
    of its forms at `ph` come from Henderson-Hasselbalch with the group's
    typical pKa. A finding is returned when (a) the form in the SMILES is not
    the predominant one (`mixed=False`), or (b) a pKa next to the written form
    is within NEAR_PKA of `ph` (`mixed=True`: both forms are populated, there
    is no right answer to give). It changes NOTHING: the SMILES is decided by
    the user (decision #4 of the project, the reactive species is fixed by
    hand).
    """
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    findings = []
    for g in IONISABLE_GROUPS:
        pops = form_populations(g.pkas, ph)
        best = max(range(len(pops)), key=pops.__getitem__)
        for j, (smarts, desc, _written) in enumerate(g.forms):
            n = _anchor_count(m, smarts)
            if not n:
                continue
            what = f"{desc} (x{n})" if n > 1 else desc
            # the pKa that separates the written form from the predominant one
            # (or, if it is the predominant one, its neighbours)
            if j == best:
                near = [b for b in (j - 1, j) if 0 <= b < len(g.pkas)
                        and abs(ph - g.pkas[b]) < NEAR_PKA]
            elif abs(j - best) == 1 and \
                    abs(ph - g.pkas[min(j, best)]) < NEAR_PKA:
                near = [min(j, best)]
            else:
                near = []
            if near:
                b = near[0]
                lo, hi = g.forms[b][1], g.forms[b + 1][1]
                findings.append(ProtonationFinding(
                    what,
                    f"pKa {g.pkas[b]:g} is within {NEAR_PKA:g} unit of "
                    f"pH {ph:.1f}: both forms are populated ({lo} "
                    f"{_pct(pops[b])}, {hi} {_pct(pops[b + 1])}); choose the "
                    f"reactive species on purpose [model: {g.source}]",
                    True))
            elif j != best:
                findings.append(ProtonationFinding(
                    what,
                    f"at pH {ph:.1f} it is mostly the {g.forms[best][1]}: "
                    f"{g.forms[best][2]} ({_pct(pops[best])}; the form you "
                    f"wrote, {_pct(pops[j])}) [model: {g.source}]",
                    False))
    return findings


def report_protonation(smiles: str, ph: float, charge: int) -> None:
    """check_protonation + the warning. Silent if there is nothing to say."""
    findings = check_protonation(smiles, ph)
    if not findings:
        return
    detail = "\n".join(f"    - {f.what}: {f.advice}" for f in findings)
    if any(not f.mixed for f in findings):
        verdict = ("If that is the reactive species you want, ignore this; if "
                   "you copied a SMILES in another protonation state, fix it "
                   "NOW: the docking, the charges and the MD are done on the "
                   "species you write.")
    else:
        verdict = ("No form is wrong at this pH: the docking, the charges and "
                   "the MD are done on the one you write, so pick it on "
                   "purpose.")
    LOG.warning(
        "ligprep: ionisable groups of the SMILES checked at pH %.1f (typical "
        "pKa of a model compound per group, Henderson-Hasselbalch, each site "
        "on its own; the pKa of your ligand can differ by several units, and "
        "sites that titrate together, as in a diamine or a diacid, shift each "
        "other):\n%s\n"
        "  Formal charge of the SMILES you passed: %+d. %s\n"
        "  To silence: --no-check-protonation",
        ph, detail, charge, verdict)


def check_stereo(smiles: str, mol3d) -> dict:
    """Compare the stereochemistry of the SMILES with that of the 3D geometry.

    Two different things:
      * centres left UNSPECIFIED in the SMILES -> ETKDG chooses one. It is
        reproducible (fixed seed) but ARBITRARY: with a chiral substrate you
        have to say which one you want, or you are simulating whichever
        enantiomer came out.
      * specified centres that do NOT match the 3D -> that is a failure.

    Returns {"sin_especificar": [...], "discrepancias": [...]}.
    """
    from rdkit import Chem

    flat = Chem.MolFromSmiles(smiles)
    if flat is None:
        return {"sin_especificar": [], "discrepancias": []}
    Chem.AssignStereochemistry(flat, cleanIt=True, force=True,
                               flagPossibleStereoCenters=True)
    asked = dict(Chem.FindMolChiralCenters(
        flat, includeUnassigned=True, useLegacyImplementation=False))

    m3 = Chem.Mol(mol3d)
    try:
        Chem.AssignStereochemistryFrom3D(m3)
    except Exception:                                         # pragma: no cover  # noqa: BLE001
        return {"sin_especificar": [], "discrepancias": []}
    got = dict(Chem.FindMolChiralCenters(
        m3, includeUnassigned=True, useLegacyImplementation=False))

    unspecified, mismatches = [], []
    for idx, cip in asked.items():
        real = got.get(idx, "?")
        if cip == "?":
            unspecified.append((idx, real))
        elif real != cip:
            mismatches.append((idx, cip, real))
    return {"sin_especificar": unspecified, "discrepancias": mismatches}


def report_stereo(smiles: str, mol3d) -> dict:
    """check_stereo + the corresponding warnings."""
    res = check_stereo(smiles, mol3d)
    if res["discrepancias"]:
        detail = ", ".join(f"atom {i}: you asked for {q} and {r} came out"
                           for i, q, r in res["discrepancias"])
        raise StageError(
            f"[ligprep] the 3D geometry does not honour the stereochemistry of "
            f"the SMILES ({detail}). It is a failure of the conversion, not "
            f"something that can be ignored: you would be simulating another "
            f"molecule.")
    if res["sin_especificar"]:
        detail = ", ".join(f"atom {i} -> ended up {r}"
                           for i, r in res["sin_especificar"])
        LOG.warning(
            "ligprep: the SMILES has %d chiral centre(s) left UNSPECIFIED and "
            "the 3D geometry chose one: %s. It is reproducible (fixed seed) "
            "but arbitrary. If the substrate is chiral, write the "
            "configuration in the SMILES (@ / @@) or you are going to simulate "
            "whichever enantiomer came up.",
            len(res["sin_especificar"]), detail)
    return res
