"""Stage 9 - tleap: solvation, ions and 150 mM salt in TWO passes (spec §5.9).

Common header: ff14SB + TIP3P + gaff + Joung-Cheatham ions + cofactor
(.prep/.lib + .frcmod) + ligand (.lib + .frcmod).

Background salt of 150 mM NaCl ON TOP OF neutralising, in TWO passes (tleap
cannot count waters and reuse the number in the same run):
  Pass 1: addions Na+ 0 ; solvateoct TIP3PBOX 10.0 ; savepdb ; count waters.
  N = round(waters/370)  (~1 NaCl pair per 370 waters ~ 0.15 M).  In general:
      N = round(salt_mM * waters / 55500)   (== waters/370 at 150 mM).
  Pass 2: identical + N Na+ and N Cl- in waters of solv_p1.pdb chosen with a
  fixed seed (the rule of addionsrand, which seeds from the clock: F111) ;
  saveamberparm.

salt_mM = 0 -> only neutralise (it reproduces old systems with no salt).

Everything is configurable and the defaults are those of the protocol:
--salt-mM 150, --salt-cation Na+, --salt-anion Cl-, --protein-ff ff14SB,
--water tip3p, --buffer 10, --box-shape oct. The NEUTRALISATION is always done
(it does not depend on --salt-mM) and with both signs, so it works whether the
system ends up net negative (the usual with NADPH/FAD) or positive: tleap adds
0 of the one that is not needed.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

from . import membrane, membrane_orient, pdbio
from .defaults import default, value
from .context import Ctx, has_cofactor, no_ligand
from .errors import PreflightError, StageError, ValidationError
from .paths import legacy
from .preflight import check_files, has_content
from .resnames import TLEAP_WATER
from .shell import copy_file, run_script

LOG = logging.getLogger("molechestra")

#: Supported water models: solvation box + the ion set that goes with it. Up to
#: 2026-09-18 the box was HARDCODED as TIP3PBOX and the ions fell silently back
#: to the TIP3P ones for any unknown model, so `--water opc` gave a mixed
#: system (leaprc of OPC + water and ions of TIP3P) without a word. Now the
#: table is the only source of truth and a model that is not here ABORTS
#: instead of falling back to the default.
#:
#: 'ions' is the frcmod of the salt fitted for that water model. For tip3p,
#: spce and tip4pew, Joung-Cheatham. Joung-Cheatham has no set for OPC or OPC3
#: (ambermd.org/AmberModels_ions.php); the Na+/K+/Cl- of frcmod.ionslm_126_opc
#: and _opc3 are those of Sengupta et al. (2021) JCIM 61, 869, fitted for that
#: water, and it is what the leaprc.water.opc/opc3 of AmberTools 26 loads
#: (F108: before, the JC of TIP4P/Ew and TIP3P were borrowed, and with metals
#: the salt changed family). 'ions_note' declares a set that is not the native
#: one of the model.
WATER_MODELS: dict[str, dict] = {
    "tip3p":   {"box": "TIP3PBOX",   "ions": "frcmod.ionsjc_tip3p",
                "sites": 3, "ions_note": None},
    "spce":    {"box": "SPCBOX",     "ions": "frcmod.ionsjc_spce",
                "sites": 3, "ions_note": None},
    "tip4pew": {"box": "TIP4PEWBOX", "ions": "frcmod.ionsjc_tip4pew",
                "sites": 4, "ions_note": None},
    "opc":     {"box": "OPCBOX",     "ions": "frcmod.ionslm_126_opc",
                "sites": 4, "ions_note": None},
    "opc3":    {"box": "OPC3BOX",    "ions": "frcmod.ionslm_126_opc3",
                "sites": 3, "ions_note": None},
}

#: Parameter models for the Li/Merz ions. The 12-6-4 adds a 1/r^4 term that
#: represents the polarisation of the ion on its surroundings; it is the one
#: recommended for multivalent cations, where the classic 12-6 does not
#: reproduce the hydration free energy and the ion-oxygen distance at the same
#: time.
#: The default is the 12-6 "normal usage" of AmberTools (CM; IOD for 3+/4+;
#: project decision of 2026-10-17, F105): the 12-6-4 needs polarisabilities
#: that lj_1264_pol.dat does not carry for common GAFF2 types (n7, n8, ns,
#: nt...), cpptraj 7.6.2 crashes when stripping a prmtop with C4, GB ignores it
#: and GROMACS does not represent it. It is left as an explicit option
#: (--ion-model 1264).
ION_MODELS = ("1264", "126", "hfe", "iod")
DEFAULT_ION_MODEL = value("ion_model")

#: distance (A) from the solute to the edge of the water box (PROJECT.md §2)
DEFAULT_BUFFER = value("buffer")

#: For tip3p/spce/tip4pew, the multivalent sets (`ions234lm_*`) carry ONLY
#: 2+/3+/4+ cations and are loaded ON TOP OF the monovalent Joung-Cheatham set.
#: For opc/opc3/fb3/fb4, `ionslm_*` carries monovalent AND multivalent ones, so
#: it replaces the monovalent one instead of adding to it (otherwise the same
#: types would be redefined twice with parameters of different families).
ION_FRCMOD_MULTI = {
    "tip3p":   ("frcmod.ions234lm_{m}_tip3p", False),
    "spce":    ("frcmod.ions234lm_{m}_spce", False),
    "tip4pew": ("frcmod.ions234lm_{m}_tip4pew", False),
    "opc":     ("frcmod.ionslm_{m}_opc", True),
    "opc3":    ("frcmod.ionslm_{m}_opc3", True),
}


def ion_frcmods(water: str, model: str, mono_frcmod: str,
                has_metals: bool) -> list[str]:
    """The ion frcmod files to load, in order.

    With no metals nothing changes with respect to before: only the monovalent
    set.
    """
    if not has_metals:
        return [mono_frcmod]
    if model not in ION_MODELS:
        raise PreflightError(
            f"[tleap] --ion-model '{model}' does not exist. Options: "
            f"{', '.join(ION_MODELS)}.")
    entry = ION_FRCMOD_MULTI.get(water)
    if entry is None:
        raise PreflightError(
            f"[tleap] there are no metal parameters for the water model "
            f"'{water}'. With metals use: "
            f"{', '.join(sorted(ION_FRCMOD_MULTI))}.")
    template, replaces = entry
    multi = template.format(m=model)
    if replaces:
        LOG.info("tleap: ions -> %s (it covers monovalent and multivalent for "
                 "%s)", multi, water.upper())
        return [multi]
    LOG.info("tleap: ions -> %s (monovalent) + %s (metals, model %s)",
             mono_frcmod, multi, model)
    return [mono_frcmod, multi]


#: molechestra water model -> the name `add12_6_4` of parmed uses to choose its
#: ion-water C4 (Li and Merz, JCTC 2014, 10, 289 and following, cited in the
#: help of the action; parmed 4.3.1). Without `watermodel`, parmed uses TIP3P.
PARMED_C4_WATER = {"tip3p": "TIP3P", "spce": "SPCE", "tip4pew": "TIP4PEW",
                  "opc": "OPC", "opc3": "OPC3"}


def mask_1264(ions_pdb: Path, water: str = "tip3p",
                 salt_resnames: tuple[str, ...] = ()) -> str | None:
    """Mask of the ions that carry the LJ of the 12-6-4 and therefore its C4.

    The non-bonded ones of ions_xtal.pdb ('separate' already took out those of
    bonded sites). With tip3p/spce/tip4pew only the 2+/3+ ones: the monovalent
    ones and the salt come from Joung-Cheatham (12-6, with no C4). With
    opc/opc3, ionslm_1264_* also replaces the monovalent ones, so all those of
    the crystal and those of the salt go in (`salt_resnames`, tleap residue
    names). None if there are none."""
    from .s01_separate import SUPPORTED_IONS
    if not Path(ions_pdb).exists():
        return None
    all_of_them = ION_FRCMOD_MULTI.get(water, ("", False))[1]
    names = {at.resname for at in pdbio.iter_atoms(ions_pdb)
             if all_of_them
             or SUPPORTED_IONS.get(at.resname, {}).get("charge", 0) >= 2}
    if all_of_them:
        names |= set(salt_resnames)
    return ":" + ",".join(sorted(names)) if names else None


def has_c4(prmtop: Path) -> bool:
    """Does the prmtop carry the C4 term of the 12-6-4? (False if it does not
    exist)"""
    if not Path(prmtop).is_file():
        return False
    with open(prmtop, encoding="utf-8", errors="replace") as fh:
        return any(l.startswith("%FLAG LENNARD_JONES_CCOEF") for l in fh)


def _add_c4(ctx: Ctx, prmtop: Path, water: str,
                salt_resnames: tuple[str, ...] = ()) -> str | None:
    """Adds the C4/r^4 term of the 12-6-4 to the non-bonded metals (F105).

    The LJ of frcmod.ions234lm_1264_* were fitted TOGETHER WITH that term:
    loading them without the C4 (which is what molechestra did: the prmtop of
    2AHJ_A came out without LENNARD_JONES_CCOEF) gives a 12-6 with parameters
    of the 12-6-4, which is neither of the two validated models. tleap does not
    add it; parmed does.
    The mask goes explicitly because add12_6_4 with no mask only touches :ZN.
    It returns the mask used, or None if there were no multivalent metals."""
    mask = mask_1264(ctx.paths.ions_pdb, water, salt_resnames)
    if mask is None:
        return None
    water_name = PARMED_C4_WATER.get(water)
    if water_name is None:
        raise PreflightError(
            f"[tleap] the 12-6-4 needs the ion-water C4 of '{water}' and "
            f"parmed only carries them for "
            f"{', '.join(sorted(PARMED_C4_WATER))}. Use another --water or "
            "--ion-model 126/hfe/iod (12-6, with no C4).")
    tmp = prmtop.with_suffix(".c4.parm7")      # .parm7: *.prmtop misses it
    tmp.unlink(missing_ok=True)                # parmed does not overwrite
    LOG.info("tleap: 12-6-4 -> C4 term for %s (water %s, parmed add12_6_4)",
             mask, water_name)
    try:
        run_script(f"parmed -n -p {prmtop.name} <<'EOF'\n"
                   f"add12_6_4 {mask} watermodel {water_name}\n"
                   f"outparm {tmp.name}\n"
                   "quit\nEOF",
                   stage="tleap", work=ctx.work, name="tleap_c4",
                   amber=True, tag="parmed")
    except StageError as e:
        missing = sorted(set(re.findall(
            r"Could not find parameters for ATOM_TYPE (\S+)", str(e))))
        if not missing:
            raise
        raise PreflightError(
            "[tleap] --ion-model 1264: the ion-system C4 is scaled with the "
            "polarisability of EACH atom type, and lj_1264_pol.dat (Miller, "
            "JACS 1990, 112, 8533) does not carry: " + ", ".join(missing) +
            ".\n"
            "  molechestra does not make up polarisabilities: use --ion-model 126 "
            "(the default, the 12-6 of Li/Merz).") from e
    if not has_content(tmp) or not has_c4(tmp):
        raise StageError(
            f"[tleap] parmed did not add the C4 term of the 12-6-4 to {mask} "
            f"({tmp.name} {'without LENNARD_JONES_CCOEF' if has_content(tmp) else 'was not generated'}). "
            "Without the C4 those parameters are not a valid model: look at "
            "scripts/tleap_c4.sh and its log.")
    tmp.replace(prmtop)
    return mask


#: "Old" force field families. Almost every published parameter set for
#: cofactors (Ryde, Walker, Suhnel, Stuchebrukhov) was fitted on parm94/parm99
#: with RESP/HF/6-31G* charges. Combining them with ff14SB/ff19SB is common
#: practice -the protein terms do not change- but it is an inconsistency that
#: has to be DECLARED in methods, not found out by a reviewer.
LEGACY_FF_FAMILIES = {"ff94", "parm94", "ff99", "parm99", "ff99sb",
                      "amber3.1"}

#: Known protein force fields (only to warn about a typo; the list is not
#: closed, which is why it is a warning and not an error).
KNOWN_PROTEIN_FF = {"ff14sb", "ff19sb", "ff15ipq", "ff99sb", "ff03.r1"}

#: ff19SB was trained and validated with OPC: using it with TIP3P is a
#: combination that has to be justified.
RECOMMENDED_FF_WATER = {"ff19sb": "opc"}

#: default background salt (physiological); the values live in
#: molechestra/defaults.py (F370)
DEFAULT_SALT_MM = value("salt_mM")
DEFAULT_CATION = value("salt_cation")
DEFAULT_ANION = value("salt_anion")

#: waters per salt pair at 1 M. N = salt_mM * waters / 55500 -> at 150 mM it
#: gives waters/370, which is the rule of the protocol.
WATERS_PER_MOLAR = 55500.0

#: seed of the choice of waters the salt replaces (F111). The same one as ETKDG
#: and Vina (PROJECT.md §2: fixed seeds).
SALT_SEED = value("salt_seed")


def choose_salt_waters(solv_p1: Path, n_pairs: int, seed: int,
                     prior_waters: int = 0, offset: int = 0) -> list[dict]:
    """Which waters of solv_p1.pdb are replaced by the salt, reproducibly
    (F111).

    It is the rule of addIonsRand (AmberTools 26, leap/commands.c): a random
    water, the ion at the position of its first atom (the O), the water leaves
    the list, alternating cation and anion. addIonsRand seeds with
    srand(time(NULL)) and takes no seed: here random.Random(seed) is used.
    Unlike addIonsRand, only the waters of the box are candidates (project
    decision, 2026-10-17): the first `prior_waters` are those of the complex
    (crystal, metal sites) and are not touched.
    'residuo' is the POSITION of the residue in the file (1, 2, 3...) and
    'etiqueta' is the `mol.N` tleap names it with: position + `offset`.
    The two match unless something deleted residues of the unit before the
    waters of the box, because tleap does NOT renumber what is left and savepdb
    does write straight through (F206: with crystallographic waters, `addions`
    deletes the ones that overlap the counterions -'Solvent present: replacing
    closest with ion'- and leaves gaps; measured with 3BOB on the GPU station, `desc
    mol` jumps from R<WAT 264> to R<WAT 266>). The order of the file counts
    because pass 1 saves with reorder_residues off; with the default, savepdb
    puts the solvent at the end and the crystallographic waters end up shifted
    behind the counterions (F111)."""
    waters: list[tuple[int, tuple[float, float, float]]] = []
    n_res, previous, last_non_water = 0, None, 0
    with open(solv_p1, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("TER"):
                previous = None
                continue
            if not line.startswith(("ATOM", "HETATM")):
                continue
            key = line[17:27]               # resname, chain, number (A000...)
            if key != previous:
                n_res += 1
                previous = key
                if line[17:20].strip() == TLEAP_WATER:
                    xyz = (float(line[30:38]), float(line[38:46]),
                           float(line[46:54]))
                    waters.append((n_res, xyz))
                else:
                    last_non_water = n_res
    waters = waters[prior_waters:]
    # the ones of the box are the final block of the unit (solvateoct adds them
    # at the end): if there is another residue after them, the index would not
    # be trustworthy
    if waters and waters[0][0] <= last_non_water:
        raise StageError(
            f"[tleap] {Path(solv_p1).name} does not have the expected order "
            f"(complex, counterions, waters of the box): residue "
            f"{last_non_water} is not water and comes after the first water of "
            f"the box ({waters[0][0]}). The salt is not placed on a doubtful "
            f"index.")
    if len(waters) - 2 * n_pairs <= 0:
        raise StageError(
            f"[tleap] {n_pairs} salt pairs do not fit in {len(waters)} waters "
            "of the box "
            "(tleap requires at least one to be left). Lower --salt-mM or "
            "enlarge --buffer.")
    return [{"residuo": residue, "etiqueta": residue + offset,
             "ion": ion, "xyz": xyz}
            for ion, (residue, xyz) in pick_salt_waters(waters, n_pairs, seed)]


def pick_salt_waters(waters: list, n_pairs: int, seed: int) -> list:
    """[(ion, water)]: the rule of addIonsRand with a seed (F111), shared by
    the water route and the membrane one (F569). A random water per ion,
    alternating cation and anion; the chosen water leaves the pool. `waters`
    is not modified."""
    import random

    pool = list(waters)
    rng = random.Random(seed)
    return [(ion, pool.pop(rng.randrange(len(pool))))
            for ion in ("cation", "anion") * n_pairs]


def membrane_salt(packed: Path, out: Path, salt_mM: float, cation: str,
                  anion: str, seed: int, prior_waters: int = 0) -> dict:
    """Background salt of a bilayer, with the convention of the water route
    (F569): N = round(salt_mM * waters / 55500) pairs ON TOP of the
    counterions packmol-memgen already put, each ion on the O of a water
    chosen with `pick_salt_waters` and that water deleted.

    `packed` is the PDB of packmol-memgen (lipids, waters, counterions; it is
    not touched) and `out` the one tleap loads. The waters are counted BEFORE
    the salt, as `tleap` counts them in pass 1. The ions go at the end, one
    residue each, written like the ones of packmol-memgen (atom name = residue
    name, the way the ion units of tleap name them).

    The first `prior_waters` waters are those of the complex (metal site,
    --keep-waters): they count for N, as in pass 1 of the water route, but
    are never replaced (project decision, 2026-10-17; revisor-cientifico
    2026-12-08: with seed 139 a metal-site water was replaced and every later
    `mol.N` shifted). `membrane.check_solute_order` guarantees the complex is
    the prefix of the packed PDB."""
    lines = Path(packed).read_text(encoding="utf-8",
                                   errors="replace").splitlines(keepends=True)
    waters: list[tuple[list[int], tuple[float, float, float]]] = []
    previous, serial = None, 0
    for i, line in enumerate(lines):
        if line.startswith("TER"):
            previous = None
            continue
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            serial = max(serial, int(line[6:11]))
        except ValueError:
            pass
        key = line[17:27]
        if line[17:20].strip() == TLEAP_WATER:
            if key != previous:
                waters.append(([], (float(line[30:38]), float(line[38:46]),
                                    float(line[46:54]))))
            waters[-1][0].append(i)
            if line[12:16].strip() not in ("O", "OW") and len(
                    waters[-1][0]) == 1:
                raise StageError(
                    f"[tleap] {Path(packed).name}: the water at line {i + 1} "
                    "does not start with its oxygen, so the ion would not "
                    "go where the water was. The salt is not placed (F569).")
        previous = key
    nwat = len(waters)
    if prior_waters > nwat:
        raise StageError(
            f"[tleap] {Path(packed).name} has {nwat} waters and the complex "
            f"alone has {prior_waters}: the packing lost waters of the "
            "complex. The salt is not placed (F569).")
    candidates = waters[prior_waters:]
    n_pairs = round(salt_mM * nwat / WATERS_PER_MOLAR) if salt_mM > 0 else 0
    if n_pairs and len(candidates) - 2 * n_pairs <= 0:
        raise StageError(
            f"[tleap] {n_pairs} salt pairs do not fit in the {nwat} waters "
            "packed by packmol-memgen. Lower --salt-mM or enlarge "
            "--membrane-dist-wat.")
    picks = pick_salt_waters(candidates, n_pairs, seed)
    drop = {i for _ion, (idx, _xyz) in picks for i in idx}
    body = []
    for i, line in enumerate(lines):
        if i in drop or line.startswith("END"):
            continue
        if line.startswith("TER") and (not body or body[-1].startswith("TER")):
            continue
        body.append(line)
    chosen = []
    for k, (ion, (_idx, (x, y, z))) in enumerate(picks, 1):
        name = cation if ion == "cation" else anion
        serial += 1
        body.append(f"ATOM  {serial % 100000:5d} {name:>4s} {name:>3s} S"
                    f"{k % 10000:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n")
        body.append("TER\n")
        chosen.append({"ion": ion, "name": name, "xyz": [x, y, z]})
    body.append("END\n")
    Path(out).write_bytes("".join(body).encode("utf-8"))
    return {"n_waters": nwat, "complex_waters": prior_waters,
            "pairs": n_pairs, "seed": seed,
            "cation": cation, "anion": anion,
            "regla": "F569: N = round(salt_mM * aguas / 55500) pares ademas "
                     "de los contraiones; addIonsRand con random.Random(seed)",
            "iones": chosen}


def verify_placed_salt(solv_pdb: Path, chosen: list[dict]) -> None:
    """Every ion of the salt has to have REPLACED its water (F206).

    If the `remove` did not delete the one that was chosen, the ion ends up at
    the same point as an oxygen (0.00 A) and the system is no good for MD. The
    cutoff is the one `validate` uses between heavy atoms
    (geometry.OVERLAP_CUTOFF_HEAVY), so as not to introduce a threshold of our
    own."""
    if not chosen:
        return
    import math

    from . import geometry
    ox = [(at.x, at.y, at.z) for at in pdbio.iter_atoms(solv_pdb)
          if at.resname == TLEAP_WATER and at.name in ("O", "OW")]
    cutoff = geometry.OVERLAP_CUTOFF_HEAVY
    bad = []
    for e in chosen:
        d = min((math.dist(e["xyz"], o) for o in ox), default=float("inf"))
        if d < cutoff:
            bad.append((e, d))
    if bad:
        examples = "; ".join(f"mol.{e['etiqueta']} ({e['ion']}) at {d:.2f} A"
                             for e, d in bad[:5])
        raise StageError(
            f"[tleap] {len(bad)} of {len(chosen)} salt ions ended up "
            f"overlapping a water (< {cutoff:.1f} A): {examples}. The 'remove' "
            "of pass 2 did not delete the chosen water: check the offset "
            "between the position in solv_p1.pdb and the mol.N of tleap "
            "(F206).")


def _water_oxygens(pdb: Path) -> list:
    """The O of every WAT of a PDB, in file order (the same criterion as
    `_count_waters`)."""
    return [at for at in pdbio.iter_atoms(pdb)
            if at.resname == TLEAP_WATER and at.name in ("O", "OW")]


def waters_deleted_by_addions(complex_pdb: Path, ions_p1: Path) -> list:
    """WHICH waters of the complex `addions` deleted (F218).

    F206 measures HOW MANY (water count of the complex minus that of
    ions_p1.pdb); this says which ones. tleap neither moves nor reorders what
    it loads (pass 1 saves ions_p1.pdb with reorder_residues off), so the
    waters that survive are, in order, a subsequence of those of the complex
    with their O at the SAME coordinates: both files are written with %8.3f
    and the comparison is exact, with no distance threshold. A survivor that
    does not appear in that order means the comparison is not measuring what
    we think, and it aborts."""
    after = [(a.x, a.y, a.z) for a in _water_oxygens(ions_p1)]
    deleted, j = [], 0
    for at in _water_oxygens(complex_pdb):
        if j < len(after) and (at.x, at.y, at.z) == after[j]:
            j += 1
        else:
            deleted.append(at)
    if j != len(after):
        raise StageError(
            f"[tleap] the waters of {Path(ions_p1).name} (after addions) are "
            f"not, in order and at the same coordinates, those of "
            f"{Path(complex_pdb).name}: {len(after) - j} of them could not be "
            "matched. Without that there is no telling which crystal waters "
            "addions deleted (F218); check the leap.log of pass 1.")
    return deleted


def _ion_element(at) -> str:
    """Element of a crystal ion/metal atom of the complex, or "".

    The element column decides; without it, only a monoatomic residue whose
    atom is named like the residue (ZN/ZN) counts, so that the CA of a protein
    is not taken for calcium."""
    from .metalsites import CUTOFF_O_GENERIC
    from .s01_separate import METAL_ELEMENTS
    el = (at.element or "").strip().upper()
    if not el and at.name.upper() == at.resname.upper():
        el = at.name.upper()
    return el if el in METAL_ELEMENTS or el in CUTOFF_O_GENERIC else ""


def describe_deleted_waters(deleted: list, complex_pdb: Path,
                            ligands: set[str]) -> list[dict]:
    """For each water `addions` deleted: its name in complex.pdb, the crystal
    ions whose first shell it was in, the nearest one, and how far the ligand
    was (F218).

    First shell = O inside the published M-O cutoff of that element
    (metalsites.CUTOFF_O_GENERIC: Harding 2006 Table 3 / MESPEUS 2024, the
    cutoffs of F189/F190 that 'protonate' and 'recprep' use). A metal with no
    published cutoff gets MAX_PUBLISHED_CUTOFF, the widest of that table: the
    conservative side, and no new number. 'tipo' separates the metals
    (s01_separate.METAL_ELEMENTS) from the alkalis (Na+, K+, Li+), with the
    same split as F192. For the ligand there is no published cutoff of
    "near": only the distance is reported."""
    from . import metalsites
    from .s01_separate import METAL_ELEMENTS
    atoms = list(pdbio.iter_atoms(complex_pdb))
    ions = [(a, el) for a in atoms
            if a.resname != TLEAP_WATER and (el := _ion_element(a))]
    lig = [(a.x, a.y, a.z) for a in atoms
           if a.resname in ligands
           and (a.element or a.name[:1]).strip().upper() != "H"]
    out = []
    for w in deleted:
        o = (w.x, w.y, w.z)
        shell, nearest, d_near = [], None, math.inf
        for a, el in ions:
            d = math.dist(o, (a.x, a.y, a.z))
            label = f"{a.resname} {a.chain}{a.resseq}"
            if d < d_near:
                d_near = d
                nearest = {"ion": label, "elemento": el, "d": round(d, 3)}
            published = el in metalsites.CUTOFF_O_GENERIC
            cutoff = (metalsites.CUTOFF_O_GENERIC[el] if published
                      else metalsites.MAX_PUBLISHED_CUTOFF)
            if d <= cutoff:
                shell.append({"ion": label, "elemento": el, "d": round(d, 3),
                              "corte": cutoff, "corte_publicado": published,
                              "tipo": ("metal" if el in METAL_ELEMENTS
                                       else "alcalino")})
        d_lig = min((math.dist(o, q) for q in lig), default=None)
        out.append({"agua": f"{w.resname} {w.chain}{w.resseq}",
                    "xyz": [w.x, w.y, w.z], "primera_esfera": shell,
                    "ion_mas_cercano": nearest,
                    "d_ligando": None if d_lig is None else round(d_lig, 3)})
    return out


def _describe(r: dict) -> str:
    near = r["ion_mas_cercano"]
    parts = [f"{near['ion']} at {near['d']:.2f} A" if near
             else "no crystal ion"]
    parts.append(f"ligand at {r['d_ligando']:.2f} A"
                 if r["d_ligando"] is not None else "no ligand")
    return f"{r['agua']} ({', '.join(parts)})"


def counterions_near_metals(complex_pdb: Path, ions_p1: Path,
                            counterions: tuple[str, ...]) -> list[dict]:
    """Counterions `addions` left inside the first-shell cutoff of a crystal
    metal (F218, scientific review).

    It is the damage measured directly: a deleted first-shell water is only
    one way of getting there, and `addions` places the counterions almost by
    the solute alone (measured in 3BOB: the same three Na+, at 16.05 / 24.14 /
    26.11 A from the Cd, with and without crystal waters), so a run without
    crystal waters can put one in the same place with nothing to delete.
    The cutoff is the published M-O one of that metal (the same as
    `describe_deleted_waters`): it is used as "where a first-shell ligand
    sits", not as an M-Cl or M-Na bond criterion, for which there is no
    source in the repo. A counterion is a residue named like `cation`/`anion`
    whose atom is NOT in the complex (a crystal ion keeps its coordinates).
    Only metals (s01_separate.METAL_ELEMENTS), as in the waters' guard."""
    from . import metalsites
    from .s01_separate import METAL_ELEMENTS
    atoms = list(pdbio.iter_atoms(complex_pdb))
    in_complex = {(a.x, a.y, a.z) for a in atoms}
    metals = [(a, el) for a in atoms
              if a.resname != TLEAP_WATER and (el := _ion_element(a))
              and el in METAL_ELEMENTS]
    out = []
    for c in pdbio.iter_atoms(ions_p1):
        if c.resname not in counterions or (c.x, c.y, c.z) in in_complex:
            continue
        for m, el in metals:
            published = el in metalsites.CUTOFF_O_GENERIC
            cutoff = (metalsites.CUTOFF_O_GENERIC[el] if published
                      else metalsites.MAX_PUBLISHED_CUTOFF)
            d = math.dist((c.x, c.y, c.z), (m.x, m.y, m.z))
            if d <= cutoff:
                out.append({"contraion": c.resname, "xyz": [c.x, c.y, c.z],
                            "ion": f"{m.resname} {m.chain}{m.resseq}",
                            "elemento": el, "d": round(d, 3),
                            "corte": cutoff, "corte_publicado": published})
    return out


def check_deleted_waters(report: list[dict],
                         near: list[dict] | None = None) -> None:
    """Names in the log the waters `addions` deleted and ABORTS if one was in
    the first shell of a metal, or if a counterion ended up inside that cutoff
    (`near`, from `counterions_near_metals`) (F218).

    Aborting and not just warning: a deleted first-shell water means that a
    counterion took its place next to the metal (addions puts the ion where
    the water was: measured 0.96 A from the deleted O in the 5 deleted waters
    of 3BOB/1F9Z/1HZY), and the site that 'protonate' and 'recprep' built with
    the published cutoff is no longer the one that goes to MD. That is a wrong
    system every later check passes. The alkalis (crystal Na+/K+/Li+) only
    warn, as in F192: they are not a metal site."""
    near = near or []
    if report:
        LOG.warning("tleap: addions deleted %d crystallographic water(s) to "
                    "put a counterion in its place: %s (F218).", len(report),
                    "; ".join(_describe(r) for r in report))
    for r in report:
        for s in r["primera_esfera"]:
            if s["tipo"] == "alcalino":
                LOG.warning("tleap: CAREFUL, %s was in the first shell of the "
                            "alkali %s (%.2f A <= %.1f A, published cutoff of "
                            "F189/F190): a counterion took its place (F218).",
                            r["agua"], s["ion"], s["d"], s["corte"])
    metal = [(r, s) for r in report for s in r["primera_esfera"]
             if s["tipo"] == "metal"]
    if not metal and not near:
        return

    def cut(s: dict) -> str:
        if s["corte_publicado"]:
            return f"cutoff {s['corte']:.1f} A"
        return (f"cutoff {s['corte']:.1f} A, the widest published one: "
                f"{s['elemento']} has none")
    found = []
    if metal:
        found.append("deleted water(s) of the first shell of a metal: "
                     + "; ".join(f"{r['agua']} at {s['d']:.2f} A from "
                                 f"{s['ion']} ({cut(s)})" for r, s in metal))
    if near:
        found.append("counterion(s) inside the first-shell cutoff of a "
                     "metal: " + "; ".join(
                         f"{c['contraion']} at {c['d']:.2f} A from {c['ion']} "
                         f"({cut(c)})" for c in near))
    raise StageError(
        "[tleap] addions (the counterions of pass 1) left a counterion in the "
        "first shell of a metal: " + " | ".join(found) + ". The site "
        "'protonate'/'recprep' built with the published cutoff (F189/F190) is "
        "no longer the one that would go to MD (F218).\n"
        "  The water names are those of complex.pdb (chain W = --keep-waters; "
        "chain M = a bonded metal site); salt_placement.json "
        "(aguas_borradas_addions, contraiones_junto_a_metal) keeps the full "
        "list.\n"
        "  CAREFUL: --keep-waters none is NOT a fix. addions places the "
        "counterions almost by the solute alone (measured in 3BOB: the same "
        "positions with and without crystal waters), so without the water the "
        "counterion will most likely land in the same place, with nothing to "
        "delete. molechestra has no option that moves a counterion: check the "
        "charge and protonation of the site and report it.")


def salt_commands(chosen: list[dict], cation: str, anion: str) -> str:
    """tleap commands that put each ion where its water was and delete it.

    `combine` keeps the box (the truncated octahedron included) and leaves the
    ions after the solute, like addIonsRand (measured on the GPU station with 1CRN:
    the same bonds of the solute, the same charge and the same box). `add`
    aborts. The waters are deleted from back to front so that the indices do
    not shift, and they are named with the tleap LABEL (mol.N), which is not
    the position in the PDB when there were residues deleted before (F206)."""
    lines = []
    for k, e in enumerate(chosen, 1):
        x, y, z = e["xyz"]
        lines += [f"s{k} = copy {cation if e['ion'] == 'cation' else anion}",
                  f"set s{k}.1.1 position {{ {x:.3f} {y:.3f} {z:.3f} }}",
                  f"mol = combine {{ mol s{k} }}"]
    lines += [f"remove mol mol.{e['etiqueta']}"
              for e in sorted(chosen, key=lambda e: -e["etiqueta"])]
    return "".join(l + "\n" for l in lines)


def input_files(ctx: Ctx) -> list[tuple[Path, str]]:
    """What 'tleap' needs in the work dir. With no ligand (F165) there is no
    LIG.lib or LIG.frcmod to ask for."""
    p = ctx.paths
    req = [(p.complex_pdb, "complex.pdb (output of 'assemble')")]
    if not no_ligand(ctx):
        req += [(p.lig_lib, f"{p.lig}.lib (output of 'param')"),
                (p.lig_frcmod, f"{p.lig}.frcmod (output of 'param')")]
    # --extra-ligand: every ligand of the set carries its own parameters
    from . import multilig
    for _smiles, rn in multilig.of_run(ctx):
        req += [(p.extra_lig_lib(rn),
                 f"{rn}.lib of the extra ligand (output of 'param')"),
                (p.extra_lig_frcmod(rn),
                 f"{rn}.frcmod of the extra ligand (output of 'param')")]
    return req


# --------------------------------------------------------------------------- #
# The tleap scripts, as PURE functions (F412).                               #
#                                                                            #
# They were f-strings inside `tleap()`, so the only way to check what they   #
# say was to read the SOURCE of that function with inspect.getsource (three  #
# tests did exactly that) or to run tleap. As functions they are checked on  #
# what they really generate.                                                 #
# --------------------------------------------------------------------------- #


def script_pass1(*, header: str, pdb_tleap: str, bonds: str,
                 cation: str, anion: str, solvate_cmd: str,
                 water_box: str, buffer: float, ions_p1: str,
                 solv_p1: str) -> str:
    """Pass 1: neutralise, save the copy right after `addions`, solvate
    and save. It counts the waters; it does NOT write a topology.
    """
    return (header +
            f"mol = loadpdb {pdb_tleap}\n"
            + bonds +
            "check mol\n"
            f"addions mol {cation} 0\n"
            f"addions mol {anion} 0\n"
            # in the order of the unit (mol.N), not with the solvent at the
            # end: choose_salt_waters reads the indices of pass 2 from here
            # (F111)
            "set default reorder_residues off\n"
            # F206: addions deletes the crystal waters that overlap a
            # counterion and tleap does NOT renumber: this copy says how
            # many it deleted (and therefore how far the mol.N of the ones
            # of the box is shifted)
            f"savepdb mol {ions_p1}\n"
            f"{solvate_cmd} mol {water_box} {buffer}\n"
            f"savepdb mol {solv_p1}\n"
            "quit\n")


def script_pass2(*, header: str, pdb_tleap: str, bonds: str,
                 cation: str, anion: str, solvate_cmd: str,
                 water_box: str, buffer: float, addsalt: str,
                 solv_pdb: str, prmtop: str, inpcrd: str) -> str:
    """Pass 2: the same as pass 1 (it is deterministic) plus the salt in
    the waters chosen with a fixed seed, and it saves the topology.

    It does NOT carry `reorder_residues off`: that one was for READING
    the indices in pass 1 (F111).
    """
    return (header +
            f"mol = loadpdb {pdb_tleap}\n"
            + bonds +
            "check mol\n"
            f"addions mol {cation} 0\n"
            f"addions mol {anion} 0\n"
            f"{solvate_cmd} mol {water_box} {buffer}\n"
            + addsalt +
            f"savepdb mol {solv_pdb}\n"
            f"saveamberparm mol {prmtop} {inpcrd}\n"
            "quit\n")


def tleap(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    check_files(input_files(ctx))
    if no_ligand(ctx):
        LOG.info("tleap: system with no ligand (--no-ligand): protein%s + "
                 "solvent + ions.", " + cofactor" if _has_cofactor(ctx)
                 else "")

    # --membrane against --water/--box-shape/--buffer: it stops before anything
    membrane.check_options(a)
    if getattr(a, "membrane", None):
        # F397: which lipids come from the BETA extension lipid_ext is
        # resolved ONCE, here, because the tleap header is built before the
        # packing and both have to agree
        _comp = membrane.composition_from_args(a)
        # F652: a contradictory --membrane-orient stops here, before packing;
        # F730: so does a --membrane-nter that is not in|out (it can arrive
        # from state.json or --config, not only from argparse)
        membrane_orient.orientation_method(a)
        membrane_orient.nter_side(a)
        _charges, _ext = membrane.available_charges(with_extension=True)
        membrane.validate(_comp, _charges)
        _needs = membrane.needs_extension(_comp, _ext)
        ctx.state.set_meta(lipid_extension=_needs)
        _w = membrane.extension_warning(_needs)
        if _w:
            LOG.warning("tleap: %s", _w)

    protein_ff = default(a, "protein_ff")
    water = default(a, "water").lower()
    buffer = default(a, "buffer")
    box_shape = default(a, "box_shape").lower()
    salt_mM = default(a, "salt_mM")
    cation = default(a, "salt_cation")
    anion = default(a, "salt_anion")
    # the same resolver 'param' used: if tleap loaded another leaprc.gaffX,
    # parameters of the ligand or of the cofactor would be missing.
    from .s06_param import resolve_ligand_ff
    gaff, _charge_model = resolve_ligand_ff(a)

    solvate_cmd = "solvateoct" if box_shape == "oct" else "solvatebox"
    model = _water_model(water, protein_ff)
    water_box = model["box"]
    has_metals = ctx.paths.ions_pdb.exists()
    ion_model = default(a, "ion_model").lower()
    ions_frcmod = ion_frcmods(water, ion_model, model["ions"], has_metals)

    _check_chain_gaps(ctx)
    # leap.log is CUMULATIVE (tleap appends each session at the end): where it
    # ends is remembered, so as to check only what THIS run writes
    since = _leap_log_size(ctx)
    pdb_tleap = _complex_for_tleap(ctx)
    ff_origin = _warn_ff_mixing(ctx, protein_ff)

    header = _build_header(ctx, protein_ff, water, gaff, ions_frcmod)
    bonds = _bond_commands(ctx)

    if getattr(a, "membrane", None):
        # the bilayer replaces the solvation in a water box: there is no
        # solvateoct and no addions, because packmol-memgen already packed
        # lipids, water and salt
        _tleap_membrane(ctx, header=header, bonds=bonds, pdb_tleap=pdb_tleap,
                        since=since, protein_ff=protein_ff, water=water,
                        gaff=gaff, salt_mM=salt_mM, cation=cation,
                        anion=anion, has_metals=has_metals,
                        ion_model=ion_model, ff_origin=ff_origin)
        return

    # -------- pass 1: count waters --------
    # leftovers of a previous attempt: the offset of F206 comes from comparing
    # the two PDBs of THIS pass, not an old one with a new one
    for old in (p.ions_p1, p.solv_p1):
        old.unlink(missing_ok=True)
    LOG.info("tleap: pass 1 (neutralise + solvate %s buffer %.1f A, count "
             "waters)", box_shape, buffer)
    script1 = script_pass1(
        header=header, pdb_tleap=pdb_tleap, bonds=bonds, cation=cation,
        anion=anion, solvate_cmd=solvate_cmd, water_box=water_box,
        buffer=buffer, ions_p1=p.ions_p1.name, solv_p1=p.solv_p1.name)
    run_script(f"tleap -f - <<'EOF'\n{script1}EOF",
               stage="tleap", work=ctx.work, name="tleap_pass1",
               amber=True, tag="tleap")
    if not has_content(p.solv_p1):
        raise StageError("[tleap] pass 1 did not generate solv_p1.pdb (check "
                         "leap.log: missing parameters of the "
                         "cofactor/ligand).")

    nwat = _count_waters(p.solv_p1)
    if nwat == 0:
        raise StageError("[tleap] no waters were counted in solv_p1.pdb.")
    if salt_mM > 0:
        N = round(salt_mM * nwat / WATERS_PER_MOLAR)
    else:
        N = 0
    LOG.info("tleap: waters counted = %d -> N pairs %s/%s = %d (salt=%.1f mM)",
             nwat, cation, anion, N, salt_mM)
    if salt_mM > 0 and N == 0:
        LOG.warning("tleap: --salt-mM %.1f with only %d waters gives 0 salt "
                    "pairs (the first pair appears from ~%d waters on). The "
                    "system is left neutralised but WITHOUT background salt.",
                    salt_mM, nwat, int(WATERS_PER_MOLAR / salt_mM * 0.5))

    # -------- pass 2: + salt + save --------
    # pass 2 repeats pass 1 (it is deterministic), so its waters are those of
    # solv_p1.pdb: they are chosen here with a fixed seed instead of
    # addionsrand (F111). Only waters of the box: those of the complex
    # (crystal, metal sites) are left alone.
    # F206: addions may have deleted some of those crystal waters (the ones
    # that overlapped a counterion); the ones LEFT are those of ions_p1 and the
    # deleted ones leave a gap in the mol.N of tleap, which does not renumber.
    complex_waters = _count_waters(ctx.work / pdb_tleap)
    if not has_content(p.ions_p1):
        raise StageError("[tleap] pass 1 did not generate ions_p1.pdb (the PDB "
                         "after addions): without it there is no telling which "
                         "waters addions deleted.")
    waters_after_addions = _count_waters(p.ions_p1)
    offset = complex_waters - waters_after_addions
    # cross-check with what tleap itself says: one line per solvent molecule
    # replaced. If they do not match, the subtraction of waters is not
    # measuring what we think it is (e.g. a water loadpdb dropped and that
    # never opened a gap).
    says_tleap = replaced_waters_in_log(_leap_log_chunk(ctx, since))
    if says_tleap != offset:
        raise StageError(
            f"[tleap] how many waters addions replaced does not add up: by "
            f"water count (complex {complex_waters} - ions_p1 "
            f"{waters_after_addions}) it is {offset}, and leap.log says "
            f"{says_tleap} ('{REPLACED_WATER_MARK}'). The mol.N of the "
            "waters of the box comes out of that difference (F206): the salt "
            "is not placed on a doubtful index. Check the leap.log of pass 1.")
    if offset < 0:
        raise StageError(
            f"[tleap] after addions there are MORE waters ({waters_after_addions}) "
            f"than in the complex ({complex_waters}): the unit does not "
            "make sense, the salt is not placed on a doubtful index.")
    if offset:
        LOG.warning("tleap: addions replaced %d crystallographic water(s) with "
                    "counterions; tleap does not renumber, so the mol.N of the "
                    "waters of the box is shifted by +%d (F206).",
                    offset, offset)
    # F218: WHICH ones, not only how many. The names must add up to the same
    # offset that leap.log and the water count gave.
    deleted = waters_deleted_by_addions(ctx.work / pdb_tleap, p.ions_p1)
    if len(deleted) != offset:
        raise StageError(
            f"[tleap] comparing the waters of {pdb_tleap} with those of "
            f"{p.ions_p1.name} gives {len(deleted)} deleted by addions, and "
            f"the water count and leap.log give {offset}: the salt is not "
            "placed on a doubtful index (F206/F218).")
    from . import multilig
    ligands = {p.lig} | {rn for _s, rn in multilig.wanted(a)}
    deleted_report = describe_deleted_waters(deleted, ctx.work / pdb_tleap,
                                             ligands)
    near_metal = counterions_near_metals(ctx.work / pdb_tleap, p.ions_p1,
                                         (cation, anion))
    chosen = (choose_salt_waters(p.solv_p1, N, SALT_SEED, waters_after_addions,
                               offset=offset)
              if N > 0 else [])
    p.salt_placement_json.write_text(json.dumps(
        {"seed": SALT_SEED, "cation": cation, "anion": anion,
         "regla": "addIonsRand (agua al azar, ion en su O), random.Random(seed)",
         "aguas_complejo_pdb": complex_waters,
         "aguas_tras_addions": waters_after_addions, "desfase_mol_n": offset,
         "aguas_borradas_addions": deleted_report,
         "contraiones_junto_a_metal": near_metal,
         "iones": chosen}, indent=1), encoding="utf-8")
    # after the json, which is the evidence; before pass 2
    check_deleted_waters(deleted_report, near_metal)
    LOG.info("tleap: pass 2 (neutralise + solvate + %d pairs %s/%s in waters "
             "chosen with seed %d + saveamberparm)", N, cation, anion,
             SALT_SEED)
    addsalt = salt_commands(chosen, cation, anion)
    script2 = script_pass2(
        header=header, pdb_tleap=pdb_tleap, bonds=bonds, cation=cation,
        anion=anion, solvate_cmd=solvate_cmd, water_box=water_box,
        buffer=buffer, addsalt=addsalt, solv_pdb=p.solv_pdb.name,
        prmtop=p.prmtop.name, inpcrd=p.inpcrd.name)
    run_script(f"tleap -f - <<'EOF'\n{script2}EOF",
               stage="tleap", work=ctx.work, name="tleap_pass2",
               amber=True, tag="tleap")

    _require_topology(ctx, since)
    # F206: the ion has to have replaced ITS water, not ended up on top of it
    verify_placed_salt(p.solv_pdb, chosen)

    _scan_leap_log(ctx, since)
    LOG.info("tleap: %s + %s generated", p.prmtop.name, p.inpcrd.name)

    c4_mask = (_add_c4(ctx, p.prmtop, water, (cation, anion))
               if has_metals and ion_model == "1264" else None)

    hmr = bool(getattr(a, "hmr", False))
    if hmr:
        _repartition_masses(ctx, p.prmtop)
        if c4_mask and not has_c4(p.prmtop):
            raise StageError(
                "[tleap] --hmr: the repartitioned prmtop lost the C4 term of "
                f"the 12-6-4 (the one from before the HMR has it: "
                f"{p.prmtop.name}.pre-hmr).")

    ctx.state.record("tleap",
                     inputs=[p.complex_pdb] + ([] if no_ligand(ctx)
                                              else [p.lig_lib]),
                     outputs=[p.prmtop, p.inpcrd, p.solv_pdb,
                              p.salt_placement_json],
                     extra={"n_waters": nwat, "nacl_pairs": N,
                            "salt_mM": salt_mM, "buffer": buffer,
                            "salt_cation": cation, "salt_anion": anion,
                            "box_shape": box_shape, "gaff": gaff,
                            "water": water, "water_box": water_box,
                            "ions_frcmod": ions_frcmod,
                            "ion_model": ion_model if has_metals else None,
                            "c4_mask": c4_mask, "salt_seed": SALT_SEED,
                            "protein_ff": protein_ff, "hmr": hmr,
                            "cofactor_ff_origin": ff_origin})
    ctx.state.set_meta(nacl_pairs=N, n_waters=nwat)


def _non_standard_charge(ctx: Ctx) -> int | None:
    """Formal charge of the ligand + cofactor, for the packmol neutralisation.

    packmol-memgen estimates the charge of the PDB from standard residues: the
    ligand and the cofactor of molechestra are not standard, so if its charge is not
    declared to it the system is left unneutralised. The values come from what
    'param' already recorded (the charge of the ligand) and its meta (the
    charge of the cofactor): nothing is estimated here.

    It returns None if neither of the two is recorded, and in that case the
    caller warns: `validate` is still the safety net, because it aborts if the
    net charge of the prmtop is not zero.
    """
    total = 0
    seen = False
    extra = (ctx.state.data.get("stages", {}).get("param", {}).get("extra")
             or {})
    q_lig = extra.get("charge")
    if q_lig is not None and not no_ligand(ctx):
        total += int(q_lig)
        seen = True
    q_cof = (ctx.state.data.get("meta") or {}).get("cofactor_charge")
    if q_cof is not None and has_cofactor(ctx):
        total += int(q_cof)
        seen = True
    return total if seen else None


def _tleap_membrane(ctx: Ctx, *, header: str, bonds: str, pdb_tleap: str,
                    since: int, protein_ff: str, water: str, gaff: str,
                    salt_mM: float, cation: str, anion: str,
                    has_metals: bool, ion_model: str,
                    ff_origin) -> None:
    """Route of the `tleap` stage when the system goes in a bilayer.

    Two steps: packmol-memgen PACKS (lipids + water + counterions around the
    complex; the background salt is added on top, F569) and tleap PARAMETERISES.
    The topology is not built by packmol-memgen
    because it does not know the RESP charges of the ligand or the frcmod of
    the cofactor.
    """
    import shlex

    a, p = ctx.args, ctx.paths
    comp = membrane.composition_from_args(a)      # F394
    charges = membrane.available_charges()
    membrane.validate(comp, charges)
    warning = membrane.counterion_warning(comp, charges, water=water)
    if warning:
        LOG.warning("tleap: %s", warning)

    complex_pdb = ctx.work / pdb_tleap
    packed = ctx.work / "bilayer.pdb"
    salted = ctx.work / "bilayer_salt.pdb"                  # F569
    packmol_inp = ctx.work / "packmol.inp"
    # leftovers of a previous attempt: checking the old bilayer as if it were
    # the new one would be worse than not checking at all
    # the _FORCED one is what PACKMOL builds by forcing everything inside the
    # restrictions when it does not converge: molechestra never reads it. The one
    # of a previous attempt is removed here; the one this run writes is kept
    # next to bilayer.pdb, as evidence of what PACKMOL did
    for old in (packed, salted, packmol_inp, ctx.work / "packmol.log",
                Path(str(packed) + "_FORCED")):
        old.unlink(missing_ok=True)

    q = _non_standard_charge(ctx)
    if q is None and (has_cofactor(ctx) or not no_ligand(ctx)):
        LOG.warning(
            "tleap: there is no recorded formal charge of the "
            "ligand/cofactor, so %s is going to neutralise counting only "
            "standard residues. If the ligand or the cofactor have a charge, "
            "the system may be left unneutralised; 'validate' stops it "
            "afterwards.", membrane.BIN)

    # F495: run_script runs with cwd=work, so the paths go by basename (as
    # every other script of this stage); ctx.work is relative with `-o sys`
    # and packmol-memgen looked for sys/sys/complex_tleap.pdb
    # F652: MEMEMBED (packmol-memgen's default), a structure already in the
    # membrane frame, or PPM3 run by molechestra, whose rigid move is applied to
    # the WHOLE complex that then goes in as pre-oriented
    orient = membrane_orient.orientation_method(a)
    # F730: which side of the bilayer the N-terminus goes to. It reaches
    # whichever program orients (packmol-memgen --n_ter -> MEMEMBED, or the
    # PPM3 deck molechestra writes); with `preoriented` nobody orients and no side
    # was chosen.
    nter = (membrane_orient.nter_side(a)
            if orient in ("memembed", "ppm3") else None)
    if nter is None and membrane_orient.nter_explicit(a):
        LOG.warning("tleap: --membrane-nter %s was ignored: with "
                    "--membrane-orient preoriented nobody orients the "
                    "structure, so its N-terminus stays on whichever side "
                    "the file already puts it.",
                    getattr(a, "membrane_nter", None))
    # F747: MEMEMBED is one draw of a stochastic search, even seeded: said
    notice = membrane_orient.method_notice(orient)
    if notice:
        LOG.warning("tleap: %s", notice)
    pack_pdb, ppm3_info, memembed_info = complex_pdb, None, None
    if orient == "ppm3":
        pack_pdb, ppm3_info = membrane_orient.orient_with_ppm3(
            complex_pdb, ctx.work, n_ter=nter)
    elif orient == "memembed":
        # F747/F811: packmol-memgen cannot seed pymemembed, so molechestra runs
        # it seeded and packs the result as pre-oriented, like PPM3
        pack_pdb, memembed_info = membrane_orient.orient_with_memembed(
            complex_pdb, ctx.work, n_ter=nter)
    cmd = membrane.command(
        comp, pdb=Path(pack_pdb.name), output_pdb=Path(packed.name),
        preoriented=orient in ("preoriented", "ppm3", "memembed"),
        nter=nter,                                                # F730
        cation=cation, anion=anion,
        nonstandard_charge=q,
        dist=getattr(a, "membrane_dist", None),
        dist_wat=getattr(a, "membrane_dist_wat", None),
        nloop=getattr(a, "membrane_nloop", None),
        lip_offset=getattr(a, "membrane_lip_offset", None),
        pbc=bool(getattr(a, "membrane_pbc", False)),              # F523
        water=water,                                              # F665
        dims=getattr(a, "membrane_dims", None))                   # F667
    LOG.info("tleap: building the %s bilayer with %s. It takes minutes and "
             "almost all of it is on a single core.",
             "/".join(comp.lipids), membrane.BIN)
    time_limit = getattr(a, "membrane_time_limit", None)          # F668
    run_script(membrane.timed(shlex.join(cmd), time_limit), stage="tleap",
               work=ctx.work, name="membrane_packmol", amber=True,
               tag="membrana")

    # F234: PACKMOL writes the PDB even if it left atoms overlapping.
    # This goes FIRST: counting lipids and monolayers on a bad packing only
    # confirms that the file exists. The criterion is the COORDINATES and not
    # the verdict of PACKMOL, which flags a perfect packing just the same
    # (measured: --lip_offset 1.2 gives the worst contact at 1.997 A and even
    # so it prints ENDED WITHOUT PERFECT PACKING).
    worst, n_tol = membrane.check_packing(
        packed, ctx.work / "packmol.log",
        lip_offset=getattr(a, "membrane_lip_offset", None),      # F498
        nloop=getattr(a, "membrane_nloop", None),
        pbc=bool(getattr(a, "membrane_pbc", False)),             # F510/F512
        dims=getattr(a, "membrane_dims", None))                  # F673
    qc = membrane.check_bilayer(packed, comp)
    count = qc.modular
    membrane.check_solute_order(complex_pdb, packed)
    # F650/F651: report only. Does the protein cross the bilayer, and how far
    # is its placement from OPM's (if the entry is in OPM)? Never aborts.
    orientation = membrane_orient.orientation_report(
        work=ctx.work, complex_pdb=complex_pdb, packed_pdb=packed,
        deposited_pdb=getattr(p, "full_pdb", None),
        input_copy=(p.input_structure_copy()
                    if hasattr(p, "input_structure_copy") else None),
        spec=getattr(a, "membrane_opm", None), asymmetric=comp.asymmetric,
        nter=nter,                                               # F730
        nter_explicit=membrane_orient.nter_explicit(a),
        method=orient)                                           # F746
    box = membrane.packmol_box(packmol_inp)
    LOG.info("tleap: bilayer ready -> %s | PACKMOL packed in %.1f x %.1f x "
             "%.1f A", ", ".join(f"{n} {rn}" for rn, n in sorted(count.items())),
             *box)

    # The box is set by `setBox vdw`, which is what packmol-memgen itself
    # generates in its leap.in (verified by running it with --onlyleapin).
    # The box is not set by hand: the packed PDB carries no CRYST1 and putting
    # exactly the PACKMOL region would leave the molecules of one edge stuck to
    # the images of the other (PACKMOL does not impose the tolerance across the
    # boundary except with --pbc). `box` is left as a CONTROL: if what tleap
    # computes departs a lot from where the packing was done, something went
    # wrong.
    #
    # The `addionsrand` of that leap.in is not used either: molechestra is
    # reproducible with a fixed seed and addionsrand is not. The neutralisation
    # is done by packmol-memgen when packing, with the charge of the ligand and
    # of the cofactor declared in --charge_pdb_delta, and 'validate' aborts if
    # the net charge of the prmtop is not zero.
    # F569: the background salt goes ON TOP of those counterions, with the
    # rule and the seed of the water route (N = round(salt_mM * waters /
    # 55500) pairs on waters chosen with SALT_SEED). packmol-memgen's --salt
    # counted the counterions inside the concentration.
    salt = membrane_salt(packed, salted, salt_mM, cation, anion, SALT_SEED,
                         prior_waters=_count_waters(complex_pdb))
    N, nwat = salt["pairs"], salt["n_waters"]
    p.salt_placement_json.write_text(json.dumps(salt, indent=1),
                                     encoding="utf-8")
    LOG.info("tleap: waters packed = %d -> N pairs %s/%s = %d (salt=%.1f mM, "
             "on top of the counterions; seed %d)", nwat, cation, anion, N,
             salt_mM, SALT_SEED)
    if salt_mM > 0 and N == 0:
        LOG.warning("tleap: --salt-mM %.1f with only %d waters gives 0 salt "
                    "pairs: the system is left neutralised but WITHOUT "
                    "background salt.", salt_mM, nwat)
    script = (header +
              f"mol = loadpdb {salted.name}\n"
              + bonds +
              "check mol\n"
              "setBox mol vdw\n"
              f"savepdb mol {p.solv_pdb.name}\n"
              f"saveamberparm mol {p.prmtop.name} {p.inpcrd.name}\n"
              "quit\n")
    run_script(f"tleap -f - <<'EOF'\n{script}EOF",
               stage="tleap", work=ctx.work, name="tleap_membrane",
               amber=True, tag="tleap")

    _require_topology(ctx, since)
    _scan_leap_log(ctx, since)
    box_warning = membrane.compare_box(p.prmtop, box)
    if box_warning:
        LOG.warning("tleap: %s", box_warning)
    real_box = membrane.prmtop_box(p.prmtop)
    LOG.info("tleap: %s + %s generated (membrane), box %s", p.prmtop.name,
             p.inpcrd.name,
             ("%.1f x %.1f x %.1f A" % real_box) if real_box else "MISSING")
    # F528: the check above only saw pairs INSIDE the cell (the packed PDB
    # carries no box). Now the box is known: the prmtop's, which is the one
    # the MD will have. `setBox vdw` + saveamberparm do not rotate: they
    # translate the coordinates of loadpdb (measured on two waters with
    # AmberTools 26), and a translation does not change minimum-image
    # distances, so the packed PDB with that box gives those of the inpcrd.
    # Same cutoff, same abort.
    worst_pbc = n_tol_pbc = None
    if real_box:
        try:
            worst_pbc, n_tol_pbc = membrane.check_packing(
                packed, ctx.work / "packmol.log",
                lip_offset=getattr(a, "membrane_lip_offset", None),
                nloop=getattr(a, "membrane_nloop", None),
                pbc=bool(getattr(a, "membrane_pbc", False)), box=real_box,
                dims=getattr(a, "membrane_dims", None))
        except PreflightError:
            # the topology is already written and 'validate' does not look at
            # periodic images (F540): do not leave it there to be used by hand
            for f in (p.prmtop, p.inpcrd, p.solv_pdb):
                Path(f).unlink(missing_ok=True)
            raise
    else:
        LOG.warning("tleap: the prmtop has no box, so the packing contacts "
                    "across the periodic boundary were not checked (F528).")
    # F667: a fixed box can be too small for the solute; the contact check
    # above cannot see it (the solute is one molecule for it)
    dims = getattr(a, "membrane_dims", None)
    image_gaps = None
    if dims:
        try:
            image_gaps = membrane.check_fixed_box(
                packed, real_box or box, membrane.PUBLISHED_CUT, dims=dims)
        except PreflightError:
            for f in (p.prmtop, p.inpcrd, p.solv_pdb):
                Path(f).unlink(missing_ok=True)
            raise
    # F665: Lipid21 with a water it was not validated with (opt-in only)
    water_warning = membrane.unvalidated_water_text(water)
    if water_warning:
        LOG.warning("tleap: %s", water_warning)
    # F524: area per molecule of each leaflet (box xy of the prmtop, or the
    # PACKMOL region if the prmtop has none) and the tabulated mismatch
    leaflets = membrane.leaflet_areas(packed, (real_box or box)[:2],
                                      comp=comp)
    membrane.log_leaflet_areas(leaflets, comp, where="tleap")

    c4_mask = (_add_c4(ctx, p.prmtop, water, (cation, anion))
               if has_metals and ion_model == "1264" else None)
    hmr = bool(getattr(a, "hmr", False))
    if hmr:
        _repartition_masses(ctx, p.prmtop)
        if c4_mask and not has_c4(p.prmtop):
            raise StageError(
                "[tleap] --hmr: the repartitioned prmtop lost the C4 term of "
                f"the 12-6-4 (the one from before is in "
                f"{p.prmtop.name}.pre-hmr).")

    lip, rat = comp.as_flags()
    ctx.state.record(
        "tleap",
        inputs=[p.complex_pdb] + ([] if no_ligand(ctx) else [p.lig_lib]),
        outputs=[p.prmtop, p.inpcrd, p.solv_pdb, packed, salted,
                 p.salt_placement_json],
        extra={"membrane": True, "lipids": lip, "lipid_ratio": rat,
               # F394: which flag the amounts went in, and the leaflets
               "lipid_amount_flag": comp.amount_flag(),
               "asymmetric": comp.asymmetric,
               "lipid_ff": membrane.LIPID_FF,
               "lipid_residues": count,
               # F392: measured and, until now, logged and thrown away. They
               # are what an area per lipid is computed from; the modular
               # residues above are NOT the number of lipids.
               "phosphorus_per_leaflet": [qc.above, qc.below],
               "leaflet_separation": qc.separation,
               "packmol_box": list(box),
               "prmtop_box": list(real_box) if real_box else None,
               "preoriented": orient == "preoriented",
               # F652: memembed | ppm3 | preoriented, and what PPM3 did
               "orientation_method": orient,
               # F730: the side of the bilayer its N-terminus was put on
               # (None with `preoriented`: nobody oriented it)
               "n_ter": nter,
               "ppm3": ppm3_info,
               # F747: seed, threads, versions and fit of the seeded
               # pymemembed run (None with ppm3 / preoriented)
               "memembed": memembed_info,
               # F650/F651: the two orientation reports (never abort)
               "orientation_check": orientation,
               "nonstandard_charge": q,
               # F393: the warning was only logged; methods has to declare it
               "fully_anionic": bool(warning),
               "worst_contact": worst,
               "pairs_below_tolerance": n_tol,
               # F528: the same with the periodic images of the prmtop box
               "worst_contact_periodic": worst_pbc,
               "pairs_below_tolerance_periodic": n_tol_pbc,
               "lip_offset": getattr(a, "membrane_lip_offset", None),
               "pbc": bool(getattr(a, "membrane_pbc", False)),
               # F667/F668: fixed box and the gap solute-image it leaves
               "dims": list(dims) if dims else None,
               "solute_image_gaps": (list(image_gaps) if image_gaps
                                     else None),
               "time_limit_h": time_limit,
               # F665: Lipid21 is validated with TIP3P only
               "water_validated": water == membrane.VALIDATED_WATER,
               "leaflets": leaflets,
               "salt_mM": salt_mM, "salt_cation": cation,
               "salt_anion": anion,
               # F569: the same keys as the water route (methods, validate)
               "n_waters": nwat, "nacl_pairs": N, "salt_seed": SALT_SEED,
               "gaff": gaff, "water": water,
               "ion_model": ion_model if has_metals else None,
               "c4_mask": c4_mask, "protein_ff": protein_ff, "hmr": hmr,
               "cofactor_ff_origin": ff_origin})
    ctx.state.set_meta(membrane=lip,
                       membrane_box=list(real_box) if real_box
                       else None, nacl_pairs=N, n_waters=nwat)


def _complex_for_tleap(ctx: Ctx) -> str:
    """A copy of complex.pdb with the FIRST residue numbered 1.

    tleap numbers the residues straight through starting from the PDB number of
    the first residue of the file, crossing chains (measured: 2GIV starts at 4
    -> its residue 34 is `mol.37`; with the first one at -2, the first two
    cannot be named). The `bond mol.N.X` of bonds.py use the index counted
    straight through from 1, so tleap is given a file that starts at 1.
    complex.pdb is not touched: the others read it with its original
    numbering."""
    src = ctx.paths.complex_pdb
    lines = src.read_text(encoding="utf-8").splitlines()
    first = None
    for i, l in enumerate(lines):
        if l.startswith(("ATOM", "HETATM")):
            key = l[17:27]
            if first is None:
                first = key
            if l[17:27] != first:
                break
            lines[i] = l[:22] + "   1 " + l[27:]
    dst = ctx.work / "complex_tleap.pdb"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst.name


def _bond_commands(ctx: Ctx) -> str:
    """`bond` for the bonds between residues noted down in bonds.json (F56).

    It resolves each end to the tleap residue number on complex.pdb and leaves
    the translation in bonds_tleap.json so that 'validate' can check that the
    prmtop has them."""
    from . import bonds
    p = ctx.paths
    declared = bonds.load(p.bonds_json)
    if not declared:
        if p.bonds_tleap_json.exists():
            p.bonds_tleap_json.unlink()
        if legacy(p.bonds_tleap_json) != p.bonds_tleap_json:
            # an old enlaces_tleap.json is left (never deleted): an empty list
            # under the new name keeps 'validate' from reading it
            p.bonds_tleap_json.write_text("[]", encoding="utf-8")
        return ""
    resolved = bonds.resolve(declared, p.complex_pdb)
    p.bonds_tleap_json.write_text(json.dumps(resolved, indent=1),
                                    encoding="utf-8")
    by_type: dict[str, int] = {}
    for e in resolved:
        by_type[e["tipo"]] = by_type.get(e["tipo"], 0) + 1
    LOG.info("tleap: %d bond(s) between residues are declared (%s)",
             len(resolved), ", ".join(f"{n} {t}" for t, n in
                                      sorted(by_type.items())))
    return "".join(c + "\n" for c in bonds.commands(resolved))


#: mass (amu) cpptraj takes the hydrogens to when repartitioning.
HMR_H_MASS = 3.024


def _repartition_masses(ctx: Ctx, prmtop: Path) -> None:
    """Hydrogen mass repartitioning on the prmtop already generated (--hmr).

    It passes mass from the heavy atoms to the H hanging off them until they
    are left at 3.024 amu. The total mass does not change, and since the
    fastest X-H vibrations are removed, the system takes dt = 4 fs instead of
    2 fs: twice the sampling per GPU hour, with no significant differences in
    thermodynamics or kinetics (Hopkins et al., JCTC 2015).

    It is done by cpptraj (already a hard dependency of 'validate' and
    'analyze') because its 'hmassrepartition' SKIPS THE SOLVENT by default,
    which is what we want: repartitioning the waters breaks SHAKE of the rigid
    water.

    The original prmtop is NOT lost: it stays as <SYS>.prmtop.pre-hmr. The
    repartitioned one takes the canonical name so that the orchestrator (which
    does `ls *.prmtop`) cannot pick the wrong one.
    """
    tmp = prmtop.with_suffix(".hmr.parm7")     # .parm7: *.prmtop misses it
    previous = Path(str(prmtop) + ".pre-hmr")
    script = (f"parm {prmtop.name}\n"
              f"hmassrepartition\n"
              f"parmwrite out {tmp.name}\n"
              "go\nquit\n")
    LOG.info("tleap: HMR - repartitioning H masses to %.3f amu (cpptraj)",
             HMR_H_MASS)
    run_script(f"cpptraj <<'EOF'\n{script}EOF",
               stage="tleap", work=ctx.work, name="tleap_hmr",
               amber=True, tag="cpptraj")
    if not tmp.exists() or tmp.stat().st_size == 0:
        raise StageError(
            "[tleap] --hmr: cpptraj did not generate the repartitioned prmtop "
            f"({tmp.name}). The non-repartitioned prmtop was left untouched in "
            f"{prmtop.name}.")
    previous.unlink(missing_ok=True)
    prmtop.rename(previous)
    tmp.rename(prmtop)
    LOG.info("tleap: HMR applied -> %s (the original is in %s). Remember that "
             "this prmtop is ONLY valid with dt=0.004; 'md-inputs' sets it on "
             "its own.", prmtop.name, previous.name)


def _stage_into_work(src_path, work: Path) -> str:
    """Copies a parameter file to the work dir and returns its basename.

    tleap handles neither quotes nor paths with spaces in its parser ->
    everything is referenced by basename from cwd=work (the paths-with-spaces
    gotcha of the protocol).

    F16: two different files with the same basename (e.g. two
    'cofactor.frcmod' from different folders) overwrote each other silently and
    tleap loaded the wrong one. If there already is one with that name and
    ANOTHER content, it is copied with a suffix."""
    import hashlib

    src = Path(src_path)
    Path(work).mkdir(parents=True, exist_ok=True)
    dst = Path(work) / src.name
    if src.resolve() == dst.resolve():
        return src.name
    if dst.exists() and _digest(dst) != _digest(src):
        mark = hashlib.sha256(str(src.resolve()).encode()).hexdigest()[:6]
        dst = Path(work) / f"{src.stem}_{mark}{src.suffix}"
        LOG.warning("tleap: there already was a different '%s' in the work "
                    "dir; this one is copied as '%s' so as not to overwrite "
                    "it.", src.name, dst.name)
    copy_file(src, dst)
    return dst.name


def _digest(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _warn_ff_mixing(ctx: Ctx, protein_ff: str) -> str | None:
    """Warns if the parameters of the cofactor come from another FF family.

    It returns the family of origin (or None) so that it is left in state.json:
    it is the datum the methods sentence is written from afterwards.
    """
    a = ctx.args
    origin = getattr(a, "cofactor_ff_origin", None)
    if not origin:
        return None
    families = {x.strip().lower() for x in str(origin).split("/") if x.strip()}
    if families & LEGACY_FF_FAMILIES:
        LOG.warning(
            "tleap: MIXING OF FORCE FIELDS. The parameters of the cofactor "
            "were developed for %s and the protein goes with %s. It is what is "
            "usually done and it runs without problems, but it has to be "
            "declared in methods (it is noted down in state.json as "
            "cofactor_ff_origin).",
            origin, protein_ff)
    return str(origin)


def _water_model(water: str, protein_ff: str) -> dict:
    """The WATER_MODELS entry for `water`, or an error that says how to get
    out.

    It also warns about two things that only show up when it is too late: a
    misspelt force field (tleap fails with a much worse message) and the
    ff19SB + TIP3P combination, which is valid but is not the one ff19SB was
    trained for.
    """
    model = WATER_MODELS.get(water)
    if model is None:
        raise PreflightError(
            f"[tleap] --water '{water}' is not supported. Models with a "
            f"verified box and ions: {', '.join(sorted(WATER_MODELS))}.\n"
            "  It does not fall back to the default on purpose: solvating with "
            "a box that is not the one of the model gives a silently mixed "
            "system.\n"
            "  If you need another model, add it to WATER_MODELS in "
            "molechestra/s09_tleap.py with its box and its ion frcmod.")

    ff = (protein_ff or "").lower()
    if ff and ff not in KNOWN_PROTEIN_FF:
        LOG.warning("tleap: --protein-ff '%s' is not in the known list (%s). "
                    "If it is a typo, tleap is going to fail doing "
                    "'source leaprc.protein.%s'.",
                    protein_ff, ", ".join(sorted(KNOWN_PROTEIN_FF)), protein_ff)
    recommended = RECOMMENDED_FF_WATER.get(ff)
    if recommended and recommended != water:
        LOG.warning("tleap: %s was trained and validated with %s water, not "
                    "with %s. The combination runs just the same, but it has "
                    "to be justified in methods (or use --water %s).",
                    protein_ff, recommended.upper(), water.upper(),
                    recommended)
    if model["ions_note"]:
        LOG.warning("tleap: ions for %s -> %s. %s.", water.upper(),
                    model["ions"], model["ions_note"])
    LOG.info("tleap: water %s (%d sites) -> box %s, ions %s",
             water.upper(), model["sites"], model["box"], model["ions"])
    return model


def _build_header(ctx: Ctx, protein_ff, water, gaff, ions_frcmod) -> str:
    a = ctx.args
    lines = [
        f"source leaprc.protein.{protein_ff}",
        f"source leaprc.water.{water}",
        f"source leaprc.{gaff}",
    ]
    if getattr(a, "membrane", None):
        # the leaprc.lipid21 of AmberTools itself says that it goes IN ADDITION
        # TO a protein leaprc ("designed to be used in addition to one of the
        # standard protein force field leaprc files"), not instead of it
        lines.append(f"source leaprc.{membrane.LIPID_FF}")
        # F397: the units of the inositol head (PI/PIP/PIP2/PIP3) and of the
        # lyso-phospholipids live in lipid_ext.lib. packmol-memgen only loads
        # it in its own --parametrize path, which molechestra does not use. It goes
        # AFTER the base force field: it adds types, it does not replace them.
        if (ctx.state.data.get("meta") or {}).get("lipid_extension"):
            lines.append("source leaprc.lipid_ext")
    lines += [f"loadamberparams {f}" for f in ions_frcmod]
    lines += _modres_header(ctx, protein_ff)
    # bonded metal sites (Fe4S4, ZAFF): after the force field of the protein,
    # so that their new types are added without overwriting anything
    from . import metalsites
    sites = metalsites.load(ctx.paths.metal_sites_json)
    if sites:
        lines += metalsites.tleap_lines(
            sites, lambda f: _stage_into_work(f, ctx.work))
    from . import metal_mcpb
    mcpb_data = metal_mcpb.load(ctx)
    if mcpb_data:
        lines += metal_mcpb.tleap_lines(
            mcpb_data, lambda f: _stage_into_work(ctx.work / f, ctx.work))
        LOG.info("tleap: %d bonded metal site(s): %s", len(sites),
                 "; ".join(s["descripcion"] for s in sites))
    # cofactor
    prep = getattr(a, "cofactor_prep", None)
    lib = getattr(a, "cofactor_lib", None)
    frc = getattr(a, "cofactor_frcmod", None)
    frc_loaded = False        # has a cofactor .frcmod already been loaded?
    if prep:
        pp = Path(prep)
        check_files([(pp, "cofactor .prep")])
        _reject_placeholder(pp)
        lines.append(f"loadamberprep {_stage_into_work(pp, ctx.work)}")
    elif lib:
        lp = Path(lib)
        check_files([(lp, "cofactor .lib/.off")])
        _reject_placeholder(lp)
        lines.append(f"loadoff {_stage_into_work(lp, ctx.work)}")
    elif not _has_cofactor(ctx):
        LOG.info("tleap: system WITHOUT a cofactor (apo mode): no cofactor "
                 "parameters are loaded.")
    else:
        auto_lib, auto_frc = _auto_cofactor_files(ctx)
        if auto_lib is None:
            raise PreflightError(
                "tleap needs parameters for the cofactor. Options:\n"
                "  * run the 'param' stage (it generates them on its own with "
                "antechamber and keeps them in the library)\n"
                "  * --cofactor-prep FILE.prep (or --cofactor-lib FILE.lib) "
                "+ --cofactor-frcmod FILE.frcmod\n"
                "  * --cofactor NAME    if you already registered it once in "
                "the library (molechestra params --list)\n"
                "  * --no-cofactor      if the system really carries no "
                "cofactor\n"
                "  See cofactors/README.md and 'molechestra doctor'.")
        _reject_placeholder(auto_lib)
        lines.append(f"loadoff {_stage_into_work(auto_lib, ctx.work)}")
        LOG.info("tleap: cofactor parameters from the 'param' stage -> %s",
                 auto_lib.name)
        if auto_frc is not None and not frc:
            _reject_placeholder(auto_frc)
            lines.append(f"loadamberparams {_stage_into_work(auto_frc, ctx.work)}")
            LOG.info("tleap: frcmod of the cofactor -> %s", auto_frc.name)
            frc_loaded = True
        prep = auto_lib   # for the warning further down
    if frc:
        fp = Path(frc)
        check_files([(fp, "cofactor .frcmod")])
        _reject_placeholder(fp)
        lines.append(f"loadamberparams {_stage_into_work(fp, ctx.work)}")
    elif (prep or lib) and not frc_loaded:
        LOG.warning("tleap: no --cofactor-frcmod (parameters of the cofactor "
                    "may be missing if the .prep does not carry them all).")
    # ligand (none in a protein on its own, F165)
    if not no_ligand(ctx):
        lines.append(f"loadoff {ctx.paths.lig_lib.name}")
        lines.append(f"loadamberparams {ctx.paths.lig_frcmod.name}")
    # --extra-ligand: each of the other ligands of the set, with its own
    # .lib and its own .frcmod (they are different molecules, not copies)
    from . import multilig
    for _smiles, rn in multilig.of_run(ctx):
        lines.append(f"loadoff {ctx.paths.extra_lig_lib(rn).name}")
        lines.append(
            f"loadamberparams {ctx.paths.extra_lig_frcmod(rn).name}")
    return "\n".join(lines) + "\n"


def _modres_header(ctx: Ctx, protein_ff: str) -> list[str]:
    """tleap lines for the modified residues of the chain: the leaprc of
    AmberTools (phosphorylated, modAA, chromophores) and the .lib/.frcmod of
    the ones 'param' parameterised."""
    from . import modres
    plans = modres.load(ctx.paths.modres_json)
    if not plans:
        return []
    lines = [f"source {rc}" for rc in modres.leaprcs(plans, protein_ff)]
    units = sorted({p["unit"] for p in plans
                    if p.get("policy") == "parametrizar"})
    own = modres.parse_variants_free(
        getattr(ctx.args, "modres_frcmod", None))
    for u in units:
        frc, lib = ctx.work / f"{u}.frcmod", ctx.work / f"{u}.lib"
        check_files([(frc, f"{u}.frcmod (modified residue, 'param' stage)"),
                     (lib, f"{u}.lib (modified residue, 'param' stage)")])
        lines += [f"loadamberparams {frc.name}", f"loadoff {lib.name}"]
        if u in own:
            fix = Path(own[u])
            check_files([(fix, f"--modres-frcmod for {u}")])
            lines.append(f"loadamberparams {_stage_into_work(fix, ctx.work)}")
            LOG.warning("tleap: %s: %s is loaded AFTER the parameters of "
                        "molechestra (its terms win). Declare it in methods.",
                        u, fix.name)
    for u in set(own) - set(units):
        LOG.warning("tleap: --modres-frcmod %s was not applied: %s is not a "
                    "residue parameterised by molechestra in this system.", u, u)
    if lines:
        LOG.info("tleap: modified residues -> %s", "; ".join(lines))
    return lines


# Maximum C(i)-N(i+1) distance of a real peptide bond. Above this, the residues
# are consecutive in the file but are NOT bonded.
PEPTIDE_MAX = 2.0


def find_chain_gaps(pdb: Path) -> list[dict]:
    """Chain gaps: residues consecutive in the PDB that are not joined.

    A crystal almost always has loops with no density. If those residues end up
    one after the other in the file, tleap BONDS them just the same: it builds
    a peptide bond of 10 A that pulls on the whole protein during the
    minimisation. There is no warning at all.

    It returns [{"chain", "res_prev", "res_next", "dist", "salto"}]."""
    import math

    residues: dict = {}
    order: list = []
    for at in pdbio.iter_atoms(pdb):
        if at.record != "ATOM":
            continue
        key = pdbio.residue_key(at)
        if key not in residues:
            residues[key] = {"resname": at.resname, "atoms": {}}
            order.append(key)
        residues[key]["atoms"][at.name.strip()] = (at.x, at.y, at.z)

    gaps = []
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        if a[0] != b[0]:
            continue                       # change of chain: it is not a gap
        c = residues[a]["atoms"].get("C")
        n = residues[b]["atoms"].get("N")
        if not (c and n):
            continue
        d = math.dist(c, n)
        jump = b[1] - a[1]
        if d > PEPTIDE_MAX:
            gaps.append({
                "chain": a[0],
                "res_prev": f"{residues[a]['resname']}{a[1]}{a[2]}".strip(),
                "res_next": f"{residues[b]['resname']}{b[1]}{b[2]}".strip(),
                "dist": round(d, 2),
                "salto": jump - 1 if jump > 1 else 0,
            })
    return gaps


def _check_chain_gaps(ctx: Ctx) -> None:
    """F6: warn (or stop) if the protein has chain gaps."""
    mode = (getattr(ctx.args, "on_gaps", None) or "warn").lower()
    if mode == "off":
        return
    gaps = find_chain_gaps(ctx.paths.complex_pdb)
    if not gaps:
        LOG.debug("tleap: no chain gaps in complex.pdb")
        return

    detail = "\n".join(
        f"    chain {h['chain']}: {h['res_prev']} -> {h['res_next']} "
        f"({h['dist']} A" + (f", ~{h['salto']} residues missing)" if h["salto"]
                             else ")")
        for h in gaps)
    msg = (f"the protein has {len(gaps)} chain gap(s): residues that follow "
           f"each other in the file and are NOT bonded.\n{detail}\n"
           "  tleap is going to join them anyway with a stretched peptide "
           "bond, and the minimisation is going to deform the protein to close "
           "it.\n"
           "  Options:  model the missing loops (the right thing) | "
           "--on-gaps ter (treat them as separate chains, it leaves charged "
           "termini) | --on-gaps off (carry on anyway, on your own "
           "responsibility).")
    if mode == "model":
        # 'separate' already modelled (or stopped at) the gaps the sequence
        # declares; if any is left, PDBFixer did not see it (a file with no
        # SEQRES, shifted numbering) and 'validate' was going to stop it just
        # the same, but later
        raise ValidationError(
            f"[tleap] {msg}\n  With --on-gaps model there should be none "
            "left: this gap is not declared by the sequence of the file, so "
            "PDBFixer does not know what to put in. Use --on-gaps ter or model "
            "it separately.")
    if mode == "abort":
        raise ValidationError(f"[tleap] {msg}")
    if mode == "ter":
        _insert_ter_at_gaps(ctx, gaps)
        return
    LOG.warning("tleap: %s", msg)


def _insert_ter_at_gaps(ctx: Ctx, gaps: list[dict]) -> None:
    """Splits the chain at the gaps by inserting TER, so that tleap does not
    join them."""
    p = ctx.paths.complex_pdb
    cuts = {(h["chain"], h["res_prev"]) for h in gaps}
    out, previous = [], None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("ATOM"):
            chain = line[21:22]
            resseq = line[22:26].strip()
            resname = line[17:20].strip()
            current = (chain, f"{resname}{resseq}")
            if previous is not None and current != previous and previous in cuts:
                out.append("TER")
            previous = current
        out.append(line)
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    LOG.warning("tleap: --on-gaps ter -> %d TER inserted in complex.pdb. The "
                "new ends are left as CHARGED termini (NH3+/COO-), which were "
                "not in the real protein: check whether that is what you "
                "want.", len(gaps))

def _auto_cofactor_files(ctx: Ctx):
    """Cofactor parameters generated by the 'param' stage (or kept in the
    library). It returns (lib, frcmod) or (None, None).

    It looks, in order: for the .lib in the work dir (the usual thing if
    'param' was run in this directory) and then in the library under the key
    'param' left in state.json."""
    p = ctx.paths
    meta = ctx.state.data.get("meta", {})
    resname = (meta.get("cofactor_lib_resname")
               or getattr(ctx.args, "cofactor_lib_resname", None)
               or getattr(ctx.args, "cofactor_resname", None))
    if resname:
        resname = str(resname).upper()[:4]
        lib = p.cof_lib(resname)
        if lib.exists():
            frc = p.cof_frcmod(resname)
            return lib, (frc if frc.exists() else None)

    key = meta.get("cofactor_param_key")
    if key:
        try:
            from .paramcache import ParamLibrary
            entry = ParamLibrary(getattr(ctx.args, "params_dir", None)) \
                .find_cofactor(key)
        except Exception as e:                     # pragma: no cover - defensive  # noqa: BLE001
            LOG.debug("tleap: could not query the library (%s)", e)
            entry = None
        if entry and not entry.get("placeholder"):
            res = entry.get("resolved") or {}
            lib = res.get("lib")
            if lib and Path(lib).exists():
                frc = res.get("frcmod")
                LOG.info("tleap: cofactor taken from the library (%s)",
                         entry.get("dir"))
                return Path(lib), (Path(frc) if frc and Path(frc).exists()
                                   else None)
    return None, None

def _has_cofactor(ctx: Ctx) -> bool:
    """Does the complex carry a cofactor? cof_chains.json (the state of the
    work dir) wins; the flags only decide when 'separate' was not run here. See
    context.has_cofactor."""
    return has_cofactor(ctx)


def _reject_placeholder(path: Path) -> None:
    """The example .prep/.frcmod that molechestra brings are PLACEHOLDERS: if they
    reached tleap they would produce a system with no physical meaning. It
    stops before that."""
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:4000]
    except OSError:
        return
    if "PLACEHOLDER" in head.upper():
        raise PreflightError(
            f"[tleap] {path} is a documented PLACEHOLDER, not real "
            "parameters.\n"
            "  Running tleap with this would give a scientifically incorrect "
            "system.\n"
            "  Nothing has to be downloaded any more: the published parameters "
            "of Ryde come with molechestra.\n"
            "    * NADPH:  --cofactor nadph-ryde      (unit NPH, charge -4)\n"
            "    * NADP+:  --cofactor nadp-ryde       NADH: --cofactor nadh-ryde\n"
            "    * NAD+:   --cofactor nad-ryde\n"
            "  Full list and provenance:  molechestra params --list\n"
            "  Or let molechestra parameterise it on its own (antechamber AM1-BCC): "
            "pass no --cofactor-prep/-lib at all.")


def _count_waters(solv_pdb: Path) -> int:
    """Counts WAT residues by their oxygen atom (spec: resname WAT, atom O)."""
    n = 0
    for at in pdbio.iter_atoms(solv_pdb):
        if at.resname == TLEAP_WATER and at.name in ("O", "OW"):
            n += 1
    return n


def _leap_log(ctx: Ctx) -> Path:
    log = ctx.paths.leap_log
    # tleap writes leap.log in cwd
    return log if log.exists() else ctx.work / "leap.log"


def _leap_log_size(ctx: Ctx) -> int:
    log = _leap_log(ctx)
    return log.stat().st_size if log.exists() else 0


#: what addIons writes in leap.log every time it deletes a solvent molecule to
#: put an ion in its place (AmberTools 26; measured on the GPU station with 3BOB /
#: 1F9Z / 1HZY: 1 / 3 / 1 per pass, the same as the offset of F206)
REPLACED_WATER_MARK = "(Replacing solvent molecule)"


def replaced_waters_in_log(text: str) -> int:
    """How many solvent molecules tleap says it replaced with an ion."""
    return text.count(REPLACED_WATER_MARK)


def _leap_log_chunk(ctx: Ctx, since: int) -> str:
    """How much leap.log (cumulative) grew from byte `since` on."""
    log = _leap_log(ctx)
    if not log.exists():
        return ""
    with open(log, "rb") as f:
        f.seek(since)
        return f.read().decode("utf-8", errors="replace")


def _require_topology(ctx: Ctx, since: int) -> None:
    """prmtop and inpcrd with content, or it aborts quoting leap.log (F103).

    When parameters are missing tleap exits with 0, leaves the prmtop at 0
    BYTES ('Parameter file was not saved') and writes the inpcrd just the same:
    measured on the GPU station with 5G6R_holo and the frcmod of the ligand empty.
    With only exists() the stage announced 'generated' and was recorded as
    done."""
    p = ctx.paths
    bad = [f"{f.name} ({'empty' if f.exists() else 'does not exist'})"
           for f in (p.prmtop, p.inpcrd) if not has_content(f)]
    if not bad:
        return
    # the detail is in the lines '** No torsion terms for atom types: ...' that
    # follow each 'teLeap: Error!' (measured on 5G6R_holo); those say nothing
    reason = re.compile(r"^\s*\*\*|could not find|not saved|fatal|"
                        r"Errors = [1-9]", re.IGNORECASE)
    lines = list(dict.fromkeys(
        l.strip() for l in _leap_log_from(ctx, since).splitlines()
        if reason.search(l)))
    raise StageError(
        "[tleap] pass 2 did not generate the topology: " + ", ".join(bad) +
        ".\n"
        "  What the leap.log of this run says:\n    "
        + ("\n    ".join(lines[:15])
           or "(nothing that explains it; look at the whole thing)")
        + "\n  The usual thing: parameters of the ligand or of the cofactor "
          "are missing (frcmod/lib of 'param').")


def _leap_log_from(ctx: Ctx, since: int) -> str:
    """What tleap wrote in leap.log from byte `since` on."""
    log = _leap_log(ctx)
    if not log.exists():
        return ""
    with open(log, "rb") as fh:
        fh.seek(since if since <= log.stat().st_size else 0)
        return fh.read().decode("utf-8", errors="replace")


def _scan_leap_log(ctx: Ctx, since: int = 0) -> None:
    """Checks leap.log for real errors, ignoring the normal 'lacking connect'.

    Only what was written from byte `since` on: the file piles up ALL the tleap
    sessions of the work dir, and re-reading it whole repeated the warnings of
    the previous runs on every run (on 2GIV, 267 'Unknown residue' from an old
    test buried those of the current run)."""
    bad = re.compile(r"could not|unknown|missing|fatal", re.IGNORECASE)
    warns = []
    text = _leap_log_from(ctx, since)
    for line in text.splitlines():
        if bad.search(line) and "lacking connect" not in line.lower():
            warns.append(line.strip())
    for w in warns[:50]:
        LOG.warning("tleap[leap.log]: %s", w)
    if warns:
        LOG.warning("tleap: %d suspicious line(s) in leap.log (worth "
                    "checking).", len(warns))
