"""Stage 7 - Select the pose and place the parameterised ligand (spec §5.7).

(a) SELECTION. Default criterion: SHORTEST distance between the reactive atom
    of the ligand and the reactive atom of the cofactor (PRODUCTIVE geometry
    for hydride transfer), NOT the best affinity. Both criteria are exposed
    (--select-by distance|affinity).
    GOTCHA: the index of the reactive atom depends on the ORDER of the SMILES
    -> it is DERIVED from --lig-reactive (RDKit index or name), it is not
    hardcoded.

(b) PLACE it by Kabsch superposition so that the complex uses the atom names
    of the .lib. The molecule is flattened into a graph of single bonds over
    heavy atoms (which avoids aromaticity/charge), GetSubstructMatches ->
    lowest RMSD -> apply (R,cA,cB) to ALL the atoms of the ref (H included).

Output: LIG_pose.pdb with the names of the .lib + control distances in the log.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .context import Ctx, has_cofactor
from .errors import PreflightError, StageError, ValidationError
from .preflight import check_files

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Algebra: Kabsch                                                              #
# --------------------------------------------------------------------------- #
def kabsch(A, B):
    """Rotates/translates A onto B. Returns (R, cA, cB, rmsd) such that
    A2 = (A - cA) @ R.T + cB  minimises the RMSD against B.

    It IS `geometry.kabsch` (F870); the name stays here because this is where
    the stage reads as a protocol. The import is inside the function because
    `geometry` imports numpy at module level and this module has to keep
    importing on a machine without it, as it always did."""
    from .geometry import kabsch as _kabsch
    return _kabsch(A, B)


def _flatten(mol):
    """A flattened copy of the molecule: every bond SINGLE, no aromaticity,
    formal charge 0. It makes the substructure matching between pose and ref
    easier."""
    from rdkit import Chem
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
    for bond in rw.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_SYMMRINGS |
                         Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
    except Exception as e:  # noqa: BLE001
        # F388: the matching carries on with the unsanitised molecule (that is
        # what it did before), but it is no longer silent
        LOG.debug("placepose: RDKit could not sanitise the flattened copy "
                  "used to match pose and reference: %s", e)
    return m


# --------------------------------------------------------------------------- #
# Loading the poses (meeko RDKitMolCreate)                                     #
# --------------------------------------------------------------------------- #
def _load_poses(dock_out: Path):
    """Returns a list of RDKit mols (one per pose, with 3D coords), using meeko
    to rebuild the connectivity from the remarks of the pdbqt (it keeps the
    atom order of the SMILES)."""
    from meeko import PDBQTMolecule, RDKitMolCreate
    from rdkit import Chem

    pmol = PDBQTMolecule.from_file(str(dock_out), skip_typing=True)
    # CAREFUL: from_pdbqt_mol() does NOT return a pose: inside it walks ALL the
    # poses of the pdbqt and returns a mol with ONE CONFORMER PER POSE. On top
    # of that it leaves _current_pose pointing at the last one, so a 'for pose
    # in pmol' that called it inside stopped after a single turn and the rest
    # of the poses were lost silently (--select-by distance was left with
    # nothing to choose from).
    mols = [m for m in RDKitMolCreate.from_pdbqt_mol(pmol) if m is not None]
    if not mols:
        return []
    base = mols[0]
    poses = []
    for cid in range(base.GetNumConformers()):
        one = Chem.Mol(base)
        one.RemoveAllConformers()
        conf = Chem.Conformer(base.GetConformer(cid))
        conf.SetId(0)
        one.AddConformer(conf, assignId=True)
        poses.append(one)
    return poses


def _reaction_to_args(ctx: Ctx) -> None:
    """Fills in --cof-reactive/--lig-reactive from reaction.json."""
    if not ctx.paths.reaction_json.exists():
        return
    from . import reactions
    try:
        info = json.loads(ctx.paths.reaction_json.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    applied = reactions.apply_to_args(info, ctx.args)
    if applied:
        LOG.info("placepose: --reaction %s -> %s", info.get("reaccion"),
                 "; ".join(applied))


def _reactive_index(mol, spec, mol2_names) -> int:
    """Resolves --lig-reactive into an RDKit atom index. It takes:
      * an integer -> a direct RDKit index (derived from the SMILES order);
      * a name -> it is looked up in the names of the .lib/.mol2."""
    if spec is None:
        raise PreflightError(
            "placepose (--select-by distance) needs --lig-reactive (the RDKit "
            "index of the reactive atom, derived from the order of the SMILES, "
            "or its name in the .lib).\n"
            "  With --extra-ligand, the reactive atom can be that of another "
            "ligand of the set: --extra-lig-reactive 'RESNAME@ATOM'.")
    s = str(spec)
    if s.lstrip("+-").isdigit():
        idx = int(s)
        if not (0 <= idx < mol.GetNumAtoms()):
            raise StageError(f"[placepose] --lig-reactive {idx} out of range "
                             f"(0..{mol.GetNumAtoms()-1}).")
        return idx
    # by name in the .lib/.mol2
    if mol2_names and s in mol2_names:
        return mol2_names.index(s)
    raise StageError(f"[placepose] --lig-reactive '{s}' is neither an index "
                     f"nor a known name of the .lib ({mol2_names}).")


# --------------------------------------------------------------------------- #
def placepose(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    import numpy as np

    # --reaction: if 'separate' already resolved it, the reactive atoms come
    # from there (the console still wins). It is re-read from the file because
    # each stage can run in a different invocation.
    _reaction_to_args(ctx)

    from . import lig_in_str
    if lig_in_str.active(ctx):
        _place_from_structure(ctx)          # F840: no docking poses
        return

    check_files([
        (p.dock_out, "dock_out.pdbqt (output of 'dock')"),
        (p.dock_energies, "dock_energies.json (output of 'dock')"),
        (p.lig_mol2, "LIG.mol2 (output of 'param'; it defines the names of the "
                     ".lib)"),
    ])

    affinities = json.loads(p.dock_energies.read_text())["affinities"]
    ref_mol, mol2_names = _load_mol2(p.lig_mol2)
    poses = _load_poses(p.dock_out)
    if len(poses) != len(affinities):
        LOG.warning("placepose: %d poses vs %d affinities (the smaller is "
                    "used)", len(poses), len(affinities))

    apo = not has_cofactor(ctx)
    cof_xyz = _cof_reactive_xyz(ctx)
    # with no cofactor the "productive geometry" does not exist: the criterion
    # becomes the Vina affinity (it is warned about explicitly).
    select_by = a.select_by or ("affinity" if cof_xyz is None else "distance")
    if select_by == "distance" and cof_xyz is None:
        raise PreflightError(
            "placepose --select-by distance needs a reactive atom of the "
            "cofactor, and this system has no cofactor (apo mode).\n"
            "  Use --select-by affinity (the default criterion in apo) or "
            "prepare the system with its cofactor.")
    if apo and not a.select_by:
        LOG.info("placepose: apo mode -> criterion = Vina affinity (there is "
                 "no cofactor to measure a productive geometry against).")

    # F25: the index of the reactive atom is in the order of the .lib, but the
    # coordinates have to be read from the POSE, which meeko rebuilds in the
    # order of the torsion tree of the pdbqt. With a rigid ligand (everything
    # in ROOT) the two orders match and the mistake does not show; with
    # rotatable bonds ANOTHER atom is read and "the pose with the productive
    # geometry" is chosen wrongly, silently. It is translated once, with the
    # same mapping the placement uses.
    # F328: --extra-lig-reactive. The productive distance can belong to a
    # ligand of the set that is NOT the main one (e.g. the substrate was
    # declared with --extra-ligand and the main --smiles is a cosubstrate).
    from . import multilig
    # an index is only safe on parameters computed in this run (the .mol2 of a
    # ligand restored from the library carries the atom order of the entry)
    multilig.check_reactive_against_params(
        a, ctx.state.data.get("meta", {}).get("extra_ligand_params") or [])
    sel_extra = multilig.selection_ligand(a, select_by=select_by)
    pose_ridx = None
    if cof_xyz is not None and select_by == "distance" and sel_extra is None:
        ridx_ref = _reactive_index(ref_mol, a.lig_reactive, mol2_names)
        first = next((q for q in poses if q is not None), None)
        if first is None:
            raise StageError("[placepose] no pose could be rebuilt with "
                             "meeko.")
        pose_ridx = _map_ref_index_to_pose(ref_mol, first, ridx_ref)
        name = (mol2_names[ridx_ref] if ridx_ref < len(mol2_names)
                else str(ridx_ref))
        if pose_ridx != ridx_ref:
            LOG.debug("placepose: the reactive atom %s is index %d in the "
                      ".lib and %d in the meeko pose", name, ridx_ref,
                      pose_ridx)

    # table of pose / affinity / productive distance
    rows = []
    for i, pose in enumerate(poses):
        aff = affinities[i] if i < len(affinities) else None
        dist = None
        if pose is not None and pose_ridx is not None:
            conf = pose.GetConformer()
            pos = conf.GetAtomPosition(pose_ridx)
            dist = float(np.linalg.norm(
                np.array([pos.x, pos.y, pos.z]) - np.array(cof_xyz)))
        rows.append({"pose": i + 1, "affinity": aff, "dist_reactive": dist})

    # F328: the productive distance of the OTHER ligands of the set, measured
    # on their own poses of the SAME run. If the main ligand declared no
    # reactive atom and exactly one of them did, that one is the criterion;
    # otherwise they are only measured and recorded.
    extra_dists = _extra_reactive_distances(ctx, cof_xyz, len(rows))
    for rn, dists in extra_dists.items():
        for r in rows:
            r.setdefault("dist_reactive_extra", {})[rn] = dists[r["pose"] - 1]
    dist_of = None
    if sel_extra is not None:
        if sel_extra not in extra_dists:
            raise StageError(
                f"[placepose] --select-by distance was asked to use the "
                f"reactive atom of {sel_extra}, and its distance could not be "
                "measured. Check --extra-lig-reactive and that 'dock' and "
                "'param' ran with the same --extra-ligand.")
        dist_of = sel_extra
        for r in rows:
            r["dist_reactive"] = extra_dists[sel_extra][r["pose"] - 1]
        LOG.info("placepose: --select-by distance measures the reactive atom "
                 "of the EXTRA ligand %s (the main ligand declares no "
                 "--lig-reactive).", sel_extra)

    # selection
    valid = [r for r in rows if poses[r["pose"] - 1] is not None]
    if not valid:
        raise StageError("[placepose] no pose could be rebuilt with meeko.")
    if select_by == "affinity":
        best = min(valid, key=lambda r: (r["affinity"]
                                         if r["affinity"] is not None else 1e9))
    else:
        withd = [r for r in valid if r["dist_reactive"] is not None]
        if not withd:
            raise StageError("[placepose] the productive distance could not be "
                             "computed; check "
                             "--lig-reactive/--cof-reactive.")
        best = min(withd, key=lambda r: r["dist_reactive"])

    # --use-pose N: an explicit and NON-interactive choice. It is what makes
    # the two-step flow possible (dock everything, look at the poses calmly,
    # and carry on afterwards with the one you chose) without needing a person
    # sitting at the terminal, which --review-pose does need.
    if getattr(a, "use_pose", None) is not None:
        asked = int(a.use_pose)
        chosen = next((r for r in rows if r["pose"] == asked), None)
        if chosen is None:
            raise PreflightError(
                f"[placepose] --use-pose {asked}: the docking left {len(rows)} "
                f"poses (1..{len(rows)}). Look at dock_energies.json or run "
                f"with --review-pose to see the table.")
        if poses[asked - 1] is None:
            raise StageError(
                f"[placepose] pose {asked} could not be rebuilt with meeko; "
                f"choose another one.")
        LOG.info("placepose: --use-pose %d -> the '%s' criterion is ignored "
                 "(it would have chosen #%d)", asked, select_by, best["pose"])
        best = chosen
        select_by = f"use-pose({asked})"

    if getattr(a, "review_pose", False):
        best = _review_pose_interactive(rows, best)

    p.pose_table.write_text(json.dumps(
        {"select_by": select_by, "cof_reactive_xyz": cof_xyz,
         "dist_reactive_of": dist_of or "main",
         "chosen_pose": best["pose"], "rows": rows}, indent=2))
    LOG.info("placepose: chosen pose = #%d | affinity=%s | reactive_dist=%s "
             "(criterion: %s)", best["pose"],
             _fmt(best["affinity"], "kcal/mol"),
             _fmt(best["dist_reactive"], "A"), select_by)

    # (b) PLACE. The coordinates of the DOCKED POSE are written in the atom
    # order of the .lib (F1). The rigid Kabsch is left only as a fallback: if
    # the parameterisation conformer is transferred, the internal torsions are
    # those of antechamber and the MD starts from a pose the docking never
    # proposed.
    pose_mol = poses[best["pose"] - 1]
    R, cA, cB, rmsd, matched, heavy_map = _superpose(ref_mol, pose_mol)
    LOG.debug("placepose: reference Kabsch RMSD=%.3f A (%d heavy atoms "
              "matched)", rmsd, matched)

    placed = _place_from_pose(ctx, ref_mol, pose_mol, mol2_names, heavy_map,
                              R, cA, cB)
    if placed is None:
        LOG.warning("placepose: the conformation of the pose could not be "
                    "transferred (no atom mapping); it falls back to the rigid "
                    "Kabsch on the parameterisation conformer. The internal "
                    "torsions are NOT those of the chosen pose.")
        placed = _apply_and_write(ctx, ref_mol, mol2_names, R, cA, cB)
        _check_placed_vs_pose(placed, pose_mol, heavy_map)
    if rmsd > 0.5:
        LOG.info("placepose: the chosen pose differs from the "
                 "parameterisation conformer by %.2f A (heavy-atom RMSD after "
                 "superposition): the docked conformation was kept.", rmsd)

    # Control distance after placing: it is measured on the ligand ALREADY
    # placed, in the order of the .lib, so it does not depend on the selection
    # route. If it does not match the distance the pose was chosen by,
    # something mapped wrongly (F25) and the choice does not mean what it says.
    if a.lig_reactive is not None and cof_xyz is not None:
        try:
            ridx = _reactive_index(ref_mol, a.lig_reactive, mol2_names)
            rc = placed[ridx]
            dctl = float(np.linalg.norm(np.array(rc) - np.array(cof_xyz)))
            name = mol2_names[ridx] if ridx < len(mol2_names) else str(ridx)
            LOG.info("placepose: control distance (reactive %s -> cofactor) "
                     "= %.3f A", name, dctl)
            expected = best.get("dist_reactive")
            if expected is not None and abs(dctl - expected) > 0.15:
                LOG.warning(
                    "placepose: the distance the pose was chosen by (%.3f A) "
                    "does NOT match the one of the ligand already placed "
                    "(%.3f A). The pose was chosen measuring another atom: "
                    "check --lig-reactive.", expected, dctl)
        except (StageError, IndexError):
            pass

    # --extra-ligand: every OTHER ligand of the set is placed in THE SAME
    # pose (pose #k is pose #k of the set, not of one ligand)
    extra_out = _place_extra_ligands(ctx, best["pose"])

    ctx.state.record("placepose",
                     inputs=[p.dock_out, p.lig_mol2],
                     outputs=[p.lig_pose, p.pose_table, *extra_out],
                     extra={"chosen_pose": best["pose"], "select_by": select_by,
                            "affinity": best["affinity"],
                            "dist_reactive": best["dist_reactive"],
                            # F328: WHICH ligand of the set that distance
                            # belongs to ('main' or the resname of an extra)
                            "dist_reactive_of": dist_of or "main",
                            "dist_reactive_extra":
                                best.get("dist_reactive_extra") or None,
                            "kabsch_rmsd": rmsd})


def _place_from_structure(ctx: Ctx) -> None:
    """F840: the pose is the ligand of the input structure (lig_struct.sdf of
    'ligprep': its heavy atoms at the structure's coordinates, the H rebuilt
    from the chemistry). It is written in the atom order of the .lib with the
    same routine as a docked pose, and then checked: the heavy atoms of
    LIG_pose.pdb must sit exactly on those of the structure."""
    import numpy as np

    from . import lig_in_str, pdbio
    a = ctx.args
    p = ctx.paths
    check_files([
        (p.lig_struct_sdf, "lig_struct.sdf (output of 'ligprep' with "
                           "--lig-in-str)"),
        (p.lig_struct_raw, "lig_struct_raw.pdb (output of 'separate' with "
                           "--lig-in-str)"),
        (p.lig_mol2, "LIG.mol2 (output of 'param'; it defines the names of "
                     "the .lib)"),
    ])
    ref_mol, mol2_names = _load_mol2(p.lig_mol2)
    pose_mol = lig_in_str.load_pose(p.lig_struct_sdf)
    R, cA, cB, rmsd, _matched, heavy_map = _superpose(ref_mol, pose_mol)
    track: dict = {}
    placed = _place_from_pose(ctx, ref_mol, pose_mol, mol2_names, heavy_map,
                              R, cA, cB, track=track)
    if placed is None:
        raise StageError(
            "[placepose] the atoms of the structure's pose could not be "
            "mapped onto those of the .lib: LIG.mol2 and lig_struct.sdf are "
            "not the same molecule. Re-run 'ligprep' and 'param' with the "
            "same --smiles.")
    raw = list(pdbio.iter_atoms(p.lig_struct_raw))
    elements = [at.GetSymbol() for at in ref_mol.GetAtoms()]
    n_heavy = sum(1 for el in elements if el.upper() not in ("H", "D"))
    if n_heavy != len(raw):
        raise ValidationError(
            f"[placepose] {p.lig_pose.name} has {n_heavy} heavy atoms and "
            f"{p.lig_struct_raw.name} has {len(raw)}: the .lib and the "
            "structure's ligand are not the same molecule. Re-run 'ligprep', "
            "'param' and 'placepose'.")
    rep = lig_in_str.heavy_dev_vs_structure(
        _pairs_with_structure(pose_mol, placed, elements, track, raw, p))
    LOG.info("placepose: %s against the structure, atom by atom: the atom "
             "furthest from the file is %s, %.4f A (RMSD %.4f A over %d "
             "heavy atoms)", p.lig_pose.name, rep["worst"], rep["max_dev"],
             rep["rmsd"], rep["n"])
    if rep["wrong_element"] or rep["max_dev"] > lig_in_str.POSE_TOL_A:
        bad = "; ".join(f"{n} {d:.4f} A" for n, d in rep["off"]
                        if d > lig_in_str.POSE_TOL_A) or "-"
        el = "; ".join(f"{n}: the file says {a}, what was written is {b}"
                       for n, a, b in rep["wrong_element"])
        raise ValidationError(
            f"[placepose] {p.lig_pose.name} is not the pose of the "
            f"structure: checked atom by atom against "
            f"{p.lig_struct_raw.name}, the worst atom is {rep['worst']}, "
            f"{rep['max_dev']:.4f} A away from where the file has it "
            f"(tolerance {lig_in_str.POSE_TOL_A} A, the 3 decimals of the "
            f"PDB format).\n"
            f"  Atoms out of place: {bad}.\n"
            + (f"  Wrong element: {el}.\n" if el else "")
            + "  The MD would not start from the ligand of the file. Re-run "
              "'ligprep', 'param' and 'placepose'.")
    dev = rep["rmsd"]

    # the productive distance, if there is a pair: informative, the pose is
    # not chosen by it
    cof_xyz = _cof_reactive_xyz(ctx)
    dist = None
    if a.lig_reactive is not None and cof_xyz is not None:
        ridx = _reactive_index(ref_mol, a.lig_reactive, mol2_names)
        dist = float(np.linalg.norm(np.array(placed[ridx])
                                    - np.array(cof_xyz)))
        LOG.info("placepose: reactive distance in the structure's pose "
                 "(%s -> cofactor) = %.3f A", mol2_names[ridx]
                 if ridx < len(mol2_names) else ridx, dist)
    lig = (ctx.state.data.get("stages", {}).get("ligprep") or {}).get(
        "extra", {}).get("pose_from_structure") or {}
    source = {k: lig.get(k) for k in ("resname", "copy", "raw_md5", "sdf_md5",
                                       "chemistry_source")}
    p.pose_table.write_text(json.dumps(
        {"select_by": "input-structure", "cof_reactive_xyz": cof_xyz,
         "dist_reactive_of": "main", "chosen_pose": 1, "pose_source": source,
         "rows": [{"pose": 1, "affinity": None, "dist_reactive": dist}]},
        indent=2))
    LOG.info("placepose: pose = the ligand of the input structure (%s %s); "
             "no docking, no selection.", source.get("resname"),
             source.get("copy"))
    ctx.state.record("placepose",
                     inputs=[p.lig_struct_sdf, p.lig_mol2],
                     outputs=[p.lig_pose, p.pose_table],
                     extra={"chosen_pose": 1, "select_by": "input-structure",
                            "affinity": None, "dist_reactive": dist,
                            "dist_reactive_of": "main",
                            "pose_source": source,
                            "heavy_rmsd_vs_structure_A": round(dev, 6),
                            "heavy_max_dev_vs_structure_A":
                                round(rep["max_dev"], 6),
                            "heavy_worst_atom": rep["worst"],
                            "kabsch_rmsd": rmsd})


def _pairs_with_structure(pose_mol, placed, elements, track, raw, p):
    """(atom of lig_struct_raw.pdb, element written, coordinates written) for
    every heavy atom of the file (F843, item 7).

    The pairing is by IDENTITY, not by proximity: the atom of the file is
    found in the pose by its name (`ligprep` keeps the names of the structure
    in the sdf), and `track` says which atom of the .lib that pose atom was
    written as. Only the names connect the three files; an sdf written before
    F843 has none, and then the order is used, with a warning."""
    from . import lig_in_str
    pose_heavy = [a.GetIdx() for a in pose_mol.GetAtoms()
                  if a.GetAtomicNum() > 1]
    names = lig_in_str.pose_heavy_names(pose_mol)
    if names is not None and len(set(names)) != len(names):
        LOG.warning("placepose: %s repeats atom names (%d names, %d "
                    "different): pairing with the structure by order.",
                    p.lig_struct_sdf.name, len(names), len(set(names)))
        names = None
    if names is None:
        LOG.warning(
            "placepose: %s does not carry the atom names of the input "
            "structure (an sdf written by an earlier version): the check "
            "against %s pairs by order. Re-run 'ligprep' to get the check "
            "by name.", p.lig_struct_sdf.name, p.lig_struct_raw.name)
    if len(pose_heavy) != len(raw):
        raise ValidationError(
            f"[placepose] {p.lig_struct_sdf.name} has {len(pose_heavy)} "
            f"heavy atoms and {p.lig_struct_raw.name} has {len(raw)}: the "
            "pose is not the one 'ligprep' built from the structure. Re-run "
            "'ligprep'.")
    where = {n: i for i, n in enumerate(names)} if names else None
    pairs = []
    for i, x in enumerate(raw):
        k = i if where is None else where.get(x.name.strip())
        if k is None:
            raise ValidationError(
                f"[placepose] atom {x.name} of {p.lig_struct_raw.name} is "
                f"not in {p.lig_struct_sdf.name}: the pose is not the one "
                "built from this structure. Re-run 'ligprep'.")
        ref_i = track.get(pose_heavy[k])
        if ref_i is None or ref_i >= len(placed):
            raise ValidationError(
                f"[placepose] atom {x.name} of {p.lig_struct_raw.name} was "
                f"not written to {p.lig_pose.name}: its coordinate would "
                "have been rebuilt instead of taken from the file. Re-run "
                "'ligprep', 'param' and 'placepose'.")
        pairs.append((x, elements[ref_i], placed[ref_i]))
    return pairs


def _extra_reactive_distances(ctx: Ctx, cof_xyz, n_poses: int) -> dict:
    """F328: {RESNAME: [distance per pose]} for the extra ligands that declared
    a reactive atom with --extra-lig-reactive.

    The distance is measured on the pose of THAT ligand in the same run (pose
    #k of `dock_out_<RESNAME>.pdbqt` is the partner of pose #k of the main
    one), with the same index translation as the main ligand (F25): the index
    of the .lib is not the index of the meeko pose.
    """
    import math

    from . import multilig
    p = ctx.paths
    atoms = multilig.reactive_atoms(ctx.args)
    if not atoms or cof_xyz is None:
        return {}
    out: dict[str, list] = {}
    for resname, atom in sorted(atoms.items()):
        dock_out = p.extra_dock_out(resname)
        mol2 = p.extra_lig_mol2(resname)
        check_files([
            (dock_out, f"dock_out_{resname}.pdbqt (output of 'dock' with "
                       f"--extra-ligand)"),
            (mol2, f"{resname}.mol2 (output of 'param'): it defines the names "
                   f"of the .lib of the extra ligand")])
        ref_mol, mol2_names = _load_mol2(mol2)
        poses = _load_poses(dock_out)
        ridx_ref = _reactive_index(ref_mol, atom, mol2_names)
        first = next((q for q in poses if q is not None), None)
        if first is None:
            raise StageError(
                f"[placepose] no pose of the extra ligand {resname} could be "
                "rebuilt with meeko: its reactive distance cannot be "
                "measured.")
        pose_ridx = _map_ref_index_to_pose(ref_mol, first, ridx_ref)
        dists = []
        for k in range(n_poses):
            pose = poses[k] if k < len(poses) else None
            if pose is None:
                dists.append(None)
                continue
            pos = pose.GetConformer().GetAtomPosition(pose_ridx)
            dists.append(float(math.dist((pos.x, pos.y, pos.z),
                                         tuple(cof_xyz))))
        LOG.info("placepose: reactive distance of the extra ligand %s (%s) "
                 "measured on %d pose(s)", resname, atom, len(poses))
        out[resname] = dists
    return out


def _place_extra_ligands(ctx: Ctx, chosen_pose: int) -> list[Path]:
    """--extra-ligand: write <RESNAME>_pose.pdb for each of the other ligands.

    The pose is NOT chosen again: Vina docked the whole set at once, so pose
    #k of `dock_out_<RESNAME>.pdbqt` is the partner of pose #k of the main
    ligand. Choosing separately would assemble a complex out of two different
    searches.
    """
    from . import multilig
    extras = multilig.of_run(ctx)
    if not extras:
        return []
    p = ctx.paths
    written: list[Path] = []
    for _smiles, resname in extras:
        dock_out = p.extra_dock_out(resname)
        mol2 = p.extra_lig_mol2(resname)
        check_files([
            (dock_out, f"dock_out_{resname}.pdbqt (output of 'dock' with "
                       f"--extra-ligand)"),
            (mol2, f"{resname}.mol2 (output of 'param'): it defines the names "
                   f"of the .lib of the extra ligand")])
        ref_mol, mol2_names = _load_mol2(mol2)
        poses = _load_poses(dock_out)
        if chosen_pose > len(poses) or poses[chosen_pose - 1] is None:
            raise StageError(
                f"[placepose] pose #{chosen_pose} was chosen for the main "
                f"ligand, but {dock_out.name} has {len(poses)} usable "
                f"pose(s) for {resname}.\n"
                "  The two files have to come from the same docking: re-run "
                "'dock' and 'placepose'.")
        pose_mol = poses[chosen_pose - 1]
        R, cA, cB, rmsd, _matched, heavy_map = _superpose(ref_mol, pose_mol)
        out = p.extra_lig_pose(resname)
        placed = _place_from_pose(ctx, ref_mol, pose_mol, mol2_names,
                                  heavy_map, R, cA, cB, out=out,
                                  resname=resname)
        if placed is None:
            LOG.warning(
                "placepose: the conformation of the pose of %s could not be "
                "transferred; it falls back to the rigid Kabsch on the "
                "parameterisation conformer. The internal torsions are NOT "
                "those of the chosen pose.", resname)
            placed = _apply_and_write(ctx, ref_mol, mol2_names, R, cA, cB,
                                      out=out, resname=resname)
            _check_placed_vs_pose(placed, pose_mol, heavy_map)
        LOG.info("placepose: extra ligand %s placed in pose #%d -> %s "
                 "(reference Kabsch RMSD %.3f A)", resname, chosen_pose,
                 out.name, rmsd)
        written.append(out)
    return written


def _superpose(ref_mol, pose_mol):
    """Matches ref and pose by substructure (flattened graph), Kabsch per
    match, returns the one with the lowest RMSD over heavy atoms.

    Returns (R, cA, cB, rmsd, n_matched, mapping) where mapping[i] = index of
    HEAVY atom i of the pose in the ref (or None if the match went the other
    way round and could not be inverted). The mapping is what makes it
    possible to write the coordinates of the pose in the order of the .lib
    instead of rotating the reference conformer."""
    import numpy as np
    from rdkit import Chem

    ref_flat = _flatten(Chem.RemoveHs(ref_mol))
    pose_flat = _flatten(Chem.RemoveHs(pose_mol))

    ref_heavy = Chem.RemoveHs(ref_mol)
    pose_heavy = Chem.RemoveHs(pose_mol)
    ref_conf = ref_heavy.GetConformer()
    pose_conf = pose_heavy.GetConformer()

    matches = ref_flat.GetSubstructMatches(pose_flat, uniquify=False,
                                           maxMatches=1000)
    if not matches:
        matches = pose_flat.GetSubstructMatches(ref_flat, uniquify=False,
                                                maxMatches=1000)
        if not matches:
            raise StageError("[placepose] there was no substructure match "
                             "between the pose and the reference ligand (even "
                             "flattened).")
        # match: idx in ref -> idx in pose (the other way round)
        best = None
        for m in matches:
            B = np.array([[pose_conf.GetAtomPosition(m[i]).x,
                           pose_conf.GetAtomPosition(m[i]).y,
                           pose_conf.GetAtomPosition(m[i]).z]
                          for i in range(len(m))])
            A = np.array([[ref_conf.GetAtomPosition(i).x,
                           ref_conf.GetAtomPosition(i).y,
                           ref_conf.GetAtomPosition(i).z]
                          for i in range(len(m))])
            R, cA, cB, rmsd = kabsch(A, B)
            if best is None or rmsd < best[3]:
                # m: idx in pose -> idx in ref, it has to be inverted
                inv = [None] * pose_heavy.GetNumAtoms()
                for ref_i, pose_i in enumerate(m):
                    inv[pose_i] = ref_i
                best = (R, cA, cB, rmsd, len(m),
                        None if any(v is None for v in inv) else tuple(inv))
        return best

    # match: idx in pose_flat -> idx in ref_flat
    best = None
    for m in matches:
        # ref indices = m ; pose indices = 0..len-1
        A = np.array([[ref_conf.GetAtomPosition(m[i]).x,
                       ref_conf.GetAtomPosition(m[i]).y,
                       ref_conf.GetAtomPosition(m[i]).z]
                      for i in range(len(m))])
        B = np.array([[pose_conf.GetAtomPosition(i).x,
                       pose_conf.GetAtomPosition(i).y,
                       pose_conf.GetAtomPosition(i).z]
                      for i in range(len(m))])
        R, cA, cB, rmsd = kabsch(A, B)
        if best is None or rmsd < best[3]:
            best = (R, cA, cB, rmsd, len(m), tuple(m))
    return best


def _map_ref_index_to_pose(ref_mol, pose_mol, ref_idx: int) -> int:
    """Translates an atom index from the order of the .lib to the order of the
    pose.

    meeko rebuilds the pose from the pdbqt, whose order is that of the torsion
    tree (ROOT and then each BRANCH). For a ligand with rotatable bonds that
    order is NOT the one of the .lib, so reading a coordinate of the pose with
    the index of the .lib returns another atom (F25)."""
    *_, heavy_map = _superpose(ref_mol, pose_mol)
    if heavy_map is None:
        raise StageError(
            "[placepose] the atoms of the pose could not be mapped onto those "
            "of the .lib, so the productive distance cannot be measured on the "
            "right atom. Use --select-by affinity.")

    # RemoveHs keeps the relative order of the heavy atoms: the i-th heavy atom
    # of each molecule is the i-th one of this list.
    ref_heavy = [at.GetIdx() for at in ref_mol.GetAtoms() if at.GetAtomicNum() > 1]
    pose_heavy = [at.GetIdx() for at in pose_mol.GetAtoms() if at.GetAtomicNum() > 1]

    if ref_idx not in ref_heavy:
        raise StageError(
            f"[placepose] --lig-reactive points at atom {ref_idx}, which is a "
            "hydrogen. The reactive atom has to be a heavy atom (the carbon or "
            "nitrogen that takes part in the reaction).")
    ref_h = ref_heavy.index(ref_idx)
    for pose_h, r in enumerate(heavy_map):
        if r == ref_h:
            return pose_heavy[pose_h]
    raise StageError(
        "[placepose] the reactive atom does not show up in the pose<->.lib "
        "mapping; the productive distance cannot be measured. Use --select-by "
        "affinity.")


def _place_from_pose(ctx: Ctx, ref_mol, pose_mol, mol2_names, heavy_map,
                     R, cA, cB, *, out: Path | None = None,
                     resname: str | None = None,
                     track: dict | None = None):
    """Writes LIG_pose.pdb with the COORDINATES OF THE POSE in the atom order
    of the .mol2/.lib (F1). Returns the list of coordinates, or None if it
    could not be done.

    `track`, if given, is filled with {atom of the pose: atom of the .lib it
    was written as}: the mapping this routine ACTUALLY used, which is what
    lets the caller check the result atom by atom (F843).

    Strategy:
      1. a full match (with H) on the flattened graph -> everything is copied
         from the pose (H included: meeko rebuilds them with coordinates).
      2. if there is no full match, the heavy atoms are copied through
         `heavy_map` and the H are put back with the ideal geometry of RDKit
         (SetTerminalAtomCoords); if that is not available, the H of the ref
         are transformed with the Kabsch.
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    pose_conf = pose_mol.GetConformer()
    pose_xyz = np.array([[pose_conf.GetAtomPosition(i).x,
                          pose_conf.GetAtomPosition(i).y,
                          pose_conf.GetAtomPosition(i).z]
                         for i in range(pose_mol.GetNumAtoms())])

    n_ref = ref_mol.GetNumAtoms()
    coords = [None] * n_ref

    # --- 1) full match, with H -------------------------------------------- #
    full = None
    try:
        ref_flat = _flatten(ref_mol)
        pose_flat = _flatten(pose_mol)
        matches = ref_flat.GetSubstructMatches(pose_flat, uniquify=False,
                                               maxMatches=1000)
        if matches and len(matches[0]) == n_ref:
            full = matches[0]
    except Exception as e:                        # pragma: no cover - defensive  # noqa: BLE001
        LOG.debug("placepose: the match with H failed (%s); going with the "
                  "heavy atoms", e)

    if full is not None:
        for pose_i, ref_i in enumerate(full):
            coords[ref_i] = pose_xyz[pose_i]
            if track is not None:
                track[pose_i] = ref_i
        LOG.info("placepose: conformation of the pose transferred in full "
                 "(%d atoms, H included)", n_ref)
    else:
        if heavy_map is None:
            return None
        ref_heavy_idx = [a.GetIdx() for a in ref_mol.GetAtoms()
                         if a.GetAtomicNum() > 1]
        pose_heavy_idx = [a.GetIdx() for a in pose_mol.GetAtoms()
                          if a.GetAtomicNum() > 1]
        if len(heavy_map) != len(pose_heavy_idx):
            return None
        for pose_i, ref_i in enumerate(heavy_map):
            if ref_i is None or ref_i >= len(ref_heavy_idx):
                return None
            coords[ref_heavy_idx[ref_i]] = pose_xyz[pose_heavy_idx[pose_i]]
            if track is not None:
                track[pose_heavy_idx[pose_i]] = ref_heavy_idx[ref_i]
        n_missing = sum(1 for c in coords if c is None)
        LOG.info("placepose: heavy atoms taken from the pose (%d); %d H put "
                 "back", n_ref - n_missing, n_missing)

    # --- 2) put back the ones missing (H the pose does not carry) --------- #
    missing = [i for i, c in enumerate(coords) if c is None]
    if missing:
        work = Chem.Mol(ref_mol)
        conf = work.GetConformer()
        for i, c in enumerate(coords):
            if c is not None:
                conf.SetAtomPosition(i, Point3D(float(c[0]), float(c[1]),
                                                float(c[2])))
        set_terminal = getattr(Chem.rdmolops, "SetTerminalAtomCoords", None)
        ref_conf = ref_mol.GetConformer()
        for i in missing:
            nbrs = [n.GetIdx() for n in work.GetAtomWithIdx(i).GetNeighbors()]
            if set_terminal is not None and len(nbrs) == 1:
                set_terminal(work, i, nbrs[0])
                pos = conf.GetAtomPosition(i)
                coords[i] = np.array([pos.x, pos.y, pos.z])
            else:
                # last resort: the H of the ref transformed by the Kabsch
                pos = ref_conf.GetAtomPosition(i)
                coords[i] = (np.array([pos.x, pos.y, pos.z]) - cA) @ R.T + cB

    placed = np.array(coords, dtype=float)
    _write_pose_pdb(ctx, ref_mol, mol2_names, placed, out=out,
                    resname=resname)
    return placed.tolist()


def _check_placed_vs_pose(placed, pose_mol, heavy_map) -> None:
    """Hard guard: if what was written does not reproduce the heavy-atom
    geometry of the pose (>0.5 A of RMSD), the MD would start from something
    the docking did not propose."""
    import numpy as np

    if heavy_map is None:
        return
    conf = pose_mol.GetConformer()
    pose_heavy_idx = [a.GetIdx() for a in pose_mol.GetAtoms()
                      if a.GetAtomicNum() > 1]
    if len(heavy_map) != len(pose_heavy_idx):
        return
    placed_arr = np.asarray(placed, float)
    rows_ref, rows_pose = [], []
    for pose_i, ref_i in enumerate(heavy_map):
        if ref_i is None:
            return
        rows_ref.append(ref_i)
        pos = conf.GetAtomPosition(pose_heavy_idx[pose_i])
        rows_pose.append([pos.x, pos.y, pos.z])
    if max(rows_ref) >= placed_arr.shape[0]:
        return
    A = placed_arr[rows_ref]
    B = np.asarray(rows_pose, float)
    rmsd = float(np.sqrt(((A - B) ** 2).sum(1).mean()))
    LOG.info("placepose: heavy-atom RMSD of what was written vs the pose = "
             "%.3f A", rmsd)
    if rmsd > 0.5:
        raise ValidationError(
            f"[placepose] LIG_pose.pdb differs by {rmsd:.2f} A (RMSD over "
            f"heavy atoms) from the chosen pose: the MD would start from a "
            f"conformation the docking never proposed.\n"
            f"  It usually means that the .mol2 of 'param' and the pose are "
            f"not the same molecule (a different SMILES, or a .mol2 of another "
            f"run).\n"
            f"  Re-run 'param' with --refresh-params and repeat 'placepose'.")


def _write_pose_pdb(ctx: Ctx, ref_mol, mol2_names, placed, *,
                    out: Path | None = None,
                    resname: str | None = None) -> None:
    """Writes LIG_pose.pdb with the names of the .lib and the given coords.

    `out`/`resname` are what let the SAME routine write the pose of an extra
    ligand of the set (--extra-ligand), each into its own file and with its
    own residue name."""
    p = ctx.paths
    out = out or p.lig_pose
    resname = (resname or ctx.args.resname or "LIG").upper()
    lines = []
    for i, atom in enumerate(ref_mol.GetAtoms()):
        name = mol2_names[i] if i < len(mol2_names) else f"{atom.GetSymbol()}{i+1}"
        el = atom.GetSymbol()
        x, y, z = placed[i]
        nm = f"{name:<4}"[:4] if len(name) >= 4 else f" {name:<3}"
        lines.append(
            f"HETATM{i+1:>5} {nm} {resname:>3} A 901    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2}")
    lines.append("TER")
    lines.append("END")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info("placepose: %s written (%d atoms, names of the .lib)",
             out.name, ref_mol.GetNumAtoms())


def _apply_and_write(ctx: Ctx, ref_mol, mol2_names, R, cA, cB, *,
                     out: Path | None = None, resname: str | None = None):
    """Applies (R,cA,cB) to ALL the atoms of the ref (H included) and writes
    LIG_pose.pdb with the names of the .lib."""
    import numpy as np

    conf = ref_mol.GetConformer()
    coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                        conf.GetAtomPosition(i).z]
                       for i in range(ref_mol.GetNumAtoms())])
    placed = (coords - cA) @ R.T + cB
    _write_pose_pdb(ctx, ref_mol, mol2_names, placed, out=out,
                    resname=resname)
    return placed.tolist()


# --------------------------------------------------------------------------- #
def _load_mol2(mol2_path: Path):
    """Loads the parameterised ligand from the .mol2: an RDKit mol (with
    coords) + the list of atom names in order (the names of the .lib)."""
    from rdkit import Chem
    # antechamber writes GAFF TYPES ('c3', 'n4', 'hx') in the column the .mol2
    # reserves for Sybyl types ('C.3', 'N.4'). The RDKit parser works out the
    # element from that column and aborts with a huge C++ dump ("Element 'c3'
    # not found"), so we translate the column BEFORE parsing. The .mol2 on disk
    # is not touched: tleap needs the GAFF types.
    txt = mol2_path.read_text(encoding="utf-8", errors="replace")
    patched = _gaff_types_to_elements(txt)
    if patched != txt:
        LOG.debug("placepose: %s read translating GAFF types into elements",
                  mol2_path.name)
        mol = Chem.MolFromMol2Block(patched, removeHs=False, sanitize=False)
    else:
        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=False,
                                   sanitize=False)
    if mol is None:
        raise StageError(f"[placepose] RDKit could not read {mol2_path.name}")
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001
        LOG.debug("placepose: sanitize of the mol2 with warnings: %s", e)
    names = _mol2_atom_names(mol2_path)
    return mol, names


# two-letter GAFF types whose element is NOT the first letter on its own
_GAFF_TWO_LETTER = {"cl": "Cl", "br": "Br"}


def _gaff_types_to_elements(text: str) -> str:
    """Returns the .mol2 with the atom type column (6a) translated from a GAFF
    type ('c3', 'na', 'hx', 'cl') into an element symbol ('C', 'N', 'H', 'Cl').

    It only touches the types that are NOT Sybyl (the Sybyl ones carry a dot:
    'C.ar')."""
    out: list[str] = []
    in_atoms = False
    for line in text.splitlines():
        if line.startswith("@<TRIPOS>ATOM"):
            in_atoms = True
            out.append(line)
            continue
        if line.startswith("@<TRIPOS>"):
            in_atoms = False
            out.append(line)
            continue
        if in_atoms:
            parts = line.split()
            if len(parts) >= 6 and "." not in parts[5]:
                low = parts[5].lower()
                parts[5] = _GAFF_TWO_LETTER.get(low[:2], parts[5][:1].upper())
                line = " ".join(parts)
        out.append(line)
    return "\n".join(out) + "\n"


def _mol2_atom_names(mol2_path: Path) -> list[str]:
    from .mol2io import names
    return names(mol2_path)


def _cof_reactive_xyz(ctx: Ctx):
    """Coords of the reactive atom of the cofactor (--cof-reactive, default
    C4N). It is looked up in the 1st separated copy of the cofactor; the
    fallback is the centre of the box."""
    from . import pdbio
    a = ctx.args
    p = ctx.paths
    cof_name = a.cof_reactive or a.center_atom or "C4N"
    xyz = _reactive_residue_xyz(ctx)
    if xyz is not None:
        return xyz
    if not has_cofactor(ctx):
        return None
    if p.cof_chains_json().exists():
        chains = [c["chain"] for c in json.loads(p.cof_chains_json().read_text())]
        for chain in chains:
            f = p.cof_raw(chain)
            if f.exists():
                for at in pdbio.iter_atoms(f):
                    if at.name == cof_name:
                        return [at.x, at.y, at.z]
    if p.center_json.exists():
        LOG.debug("placepose: using the centre of the box as the reactive atom "
                  "of the cofactor")
        return json.loads(p.center_json.read_text())["center"]
    return None


def _reactive_residue_xyz(ctx: Ctx):
    """Coords of the catalytic RESIDUE when the reaction uses it as one of the
    ends (lipases, nitrilases, transaminases): that way `--select-by distance`
    also works in enzymes with no cofactor, where before there was no choice
    but to trust the Vina score."""
    from . import pdbio
    rj = ctx.paths.reaction_json
    if not rj.exists():
        return None
    try:
        info = json.loads(rj.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    crit = next((c for c in info.get("criterios", []) if c.get("principal")),
                None)
    if not crit:
        return None
    site = next((crit[e] for e in ("donante", "aceptor")
                 if crit[e]["tipo"] == "residuo"), None)
    if site is None:
        return None
    pdb = ctx.paths.protein_amber
    if not pdb.exists():
        return None
    for at in pdbio.iter_atoms(pdb):
        if (at.chain == site["chain"] and at.resseq == site["resseq"]
                and at.name == site["atomo"]):
            LOG.info("placepose: the reactive distance is measured against "
                     "%s%d@%s (%s), which is what --reaction %s asks for",
                     site["resname"], site["resseq"], site["atomo"],
                     site.get("rol", ""), info.get("reaccion"))
            return [at.x, at.y, at.z]
    LOG.warning("placepose: %s %s:%d@%s was not found in %s; the reactive "
                "distance falls back to the atom of the cofactor.",
                site["resname"], site["chain"], site["resseq"], site["atomo"],
                pdb.name)
    return None


def _fmt(v, unit):
    return f"{v:.2f} {unit}" if isinstance(v, (int, float)) else "n/a"


def _review_pose_interactive(rows, default_best):
    print("\n=== Pose selection (placepose stage) ===")
    print("  pose | affinity(kcal/mol) | reactive_dist(A)")
    for r in rows:
        mark = " <=" if r["pose"] == default_best["pose"] else ""
        print(f"  {r['pose']:>4} | {_fmt(r['affinity'],'')!s:>10} | "
              f"{_fmt(r['dist_reactive'],'')!s:>10}{mark}")
    try:
        ans = input(f"  Choose a pose [default {default_best['pose']}]: ").strip()
    except EOFError:
        ans = ""
    if ans.isdigit():
        chosen = next((r for r in rows if r["pose"] == int(ans)), default_best)
        return chosen
    return default_best
