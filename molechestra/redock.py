"""'redock' subcommand: does the docking reproduce a pose that is already known?

The standard validation of a docking protocol: take a ligand whose pose is
known (the co-crystallised one in the input structure), dock it with the same
protocol and measure how far it lands from the original. Below 2 A RMSD it
counts as a success.

**It is a necessary but WEAK test, and that is worth saying before looking at
the number.** This is *self-docking*: the box is centred on the ligand being
searched for, the protein is in the conformation it adopted WITH that ligand
inside, and the ligand is the same. Success means that search and scoring
find a pose they were practically handed. Failure, on the other hand, IS
informative: if the protocol cannot find the known answer again, there is no
reason to trust it with an unknown one.

The RMSD is computed **with symmetry** (`rdMolAlign.CalcRMS` does the
substructure matching) and **without superposition**: both molecules are in
the receptor frame, and aligning them first would measure shape, not
position. A superposed RMSD on a self-docking gives nice values that mean
nothing.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .context import Ctx
from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")

#: RMSD (A) below which the redocking counts as a success. It is the field's
#: conventional criterion; 2.0 A is roughly the length of a C-C bond per atom,
#: that is, "the same pose with a different detail".
SUCCESS_THRESHOLD = 2.0


#: stereo layers of the standard InChI: /b double bonds, /t tetrahedral
#: centres, /m inversion (enantiomer), /s stereo type
STEREO_LAYERS = ("b", "t", "m", "s")


def stereo_layers(mol) -> dict[str, str]:
    """The stereo layers of the standard InChI of `mol`. If the molecule has
    a conformer, stereo is taken from the COORDINATES (a crystal reference has
    no labels, and a 3D pose has to stand on its geometry); otherwise from the
    labels (a SMILES)."""
    from rdkit import Chem
    m = Chem.Mol(mol)
    if m.GetNumConformers():
        Chem.AssignStereochemistryFrom3D(m)
    inchi = Chem.MolToInchi(m) or ""
    layers = {}
    for chunk in inchi.split("/")[1:]:
        if chunk and chunk[0] in STEREO_LAYERS:
            layers[chunk[0]] = chunk[1:]
    return layers


def stereo_differs(mol_smiles, ref) -> str | None:
    """F144: compare the /b, /t and /m InChI layers of the docked ligand (or
    its SMILES) with those of the reference. None if they match; otherwise a
    text with the differing layers (1GPK: /m0 against /m1 = enantiomers).

    It is needed on top of 'no unassigned stereocentres': a SMILES with
    everything assigned can assign the wrong stereoisomer."""
    a, b = stereo_layers(mol_smiles), stereo_layers(ref)
    if not a and not b:
        return None
    diff = [f"/{k}{a.get(k, '')} vs /{k}{b.get(k, '')}"
            for k in ("b", "t", "m") if a.get(k) != b.get(k)]
    return "; ".join(diff) or None


def _crystal_ligand(ctx: Ctx, resname: str):
    """The co-crystallised ligand of the input structure, as a PDB block."""
    from . import pdbio

    full = ctx.paths.full_pdb
    if not full.exists():
        raise PreflightError(
            f"[redock] cannot find {full.name}: run 'molechestra separate' "
            "first (or 'molechestra all').")
    atoms = [x for x in pdbio.iter_atoms(full) if x.resname == resname]
    if not atoms:
        present = sorted({x.resname for x in pdbio.iter_atoms(full)})
        raise PreflightError(
            f"[redock] there is no residue '{resname}' in {full.name}.\n"
            f"  Resnames present: {', '.join(present[:25])}\n"
            "  Pass the co-crystallised ligand's one with --redock-resname.")
    lines = [x.raw.rstrip("\n") for x in atoms] + ["END"]
    return "\n".join(lines), len(atoms)


def _reference(ctx: Ctx, template, resname: str | None, file: str | None):
    """Reference molecule with the bond orders of the template.

    A ligand from a crystallographic PDB carries no bond orders, so they are
    taken from the docked pose (which has them, rebuilt by meeko). If the two
    are not the SAME molecule this fails, and it is right that it fails: a
    redocking compares a ligand against itself."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if file:
        f = Path(file)
        if not f.exists():
            raise PreflightError(f"[redock] {f} does not exist")
        if f.suffix.lower() in (".sdf", ".mol"):
            ref = next(iter(Chem.SDMolSupplier(str(f), removeHs=False)), None)
            if ref is None:
                raise StageError(f"[redock] could not read {f.name} with RDKit.")
            return Chem.RemoveHs(ref), f"file {f.name}"
        block = f.read_text(encoding="utf-8", errors="replace")
        source = f"file {f.name}"
    else:
        block, _n = _crystal_ligand(ctx, resname)
        source = f"ligand '{resname}' from the input structure"

    raw = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False)
    if raw is None:
        raise StageError(f"[redock] RDKit could not read the reference ({source}).")

    template = Chem.RemoveHs(template)
    # CAREFUL: `AssignBondOrdersFromTemplate` looks for the template as a
    # SUBSTRUCTURE. If the reference were a LARGER molecule containing the
    # docked ligand, the match succeeds, the RMSD is computed over the part
    # that matches, and out comes a number that looks valid and is not. That
    # is why heavy atoms are compared BEFORE and the formula AFTER.
    if template.GetNumAtoms() != raw.GetNumAtoms():
        raise StageError(
            f"[redock] the reference ({source}) has {raw.GetNumAtoms()} "
            f"heavy atoms and the docked ligand {template.GetNumAtoms()}: "
            "they are not the same molecule.\n"
            "  A redocking validates the protocol on a KNOWN ligand: the "
            "reference has to be the same compound that was docked.\n"
            "  Comparing two different ligands is cross-docking, which is not "
            "what this subcommand does.")
    try:
        ref = AllChem.AssignBondOrdersFromTemplate(template, raw)
    except Exception as e:  # noqa: BLE001
        raise StageError(
            f"[redock] could not assign bond orders to the "
            f"reference ({source}): {e}\n"
            "  This usually happens when the reference and the docked ligand "
            "are not the same molecule, or when the PDB is missing atoms.")
    try:
        f_ref = Chem.rdMolDescriptors.CalcMolFormula(ref)
        f_tpl = Chem.rdMolDescriptors.CalcMolFormula(template)
    except Exception:                            # pragma: no cover - defensive  # noqa: BLE001
        f_ref = f_tpl = None
    if f_ref and f_ref != f_tpl:
        raise StageError(
            f"[redock] the reference is {f_ref} and the docked ligand is "
            f"{f_tpl}: they are not the same molecule, so the RMSD between "
            "them means nothing.")
    return ref, source


def redock_cmd(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    resname = getattr(a, "redock_resname", None) or getattr(
        a, "ligand_ref_resname", None)
    file = getattr(a, "redock_ref", None)
    cutoff = float(getattr(a, "redock_cutoff", None) or SUCCESS_THRESHOLD)
    if not resname and not file:
        raise PreflightError(
            "[redock] a reference pose is needed:\n"
            "  --redock-resname RES   the co-crystallised ligand of the "
            "input structure\n"
            "  --redock-ref FILE      an external reference (.pdb or .sdf)")
    if not p.dock_out.exists():
        raise PreflightError(
            f"[redock] cannot find the poses ({p.dock_out}). Run "
            "'molechestra dock' first.\n"
            "  Redocking works on the docking ALREADY run: what gets "
            "validated is the protocol as it is configured.")

    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    from .s07_placepose import _load_poses
    poses = [Chem.RemoveHs(m) for m in _load_poses(p.dock_out)]
    if not poses:
        raise StageError("[redock] could not rebuild any pose.")

    ref, source = _reference(ctx, poses[0], resname, file)
    LOG.info("redock: reference = %s (%d heavy atoms)", source,
             ref.GetNumAtoms())
    # F144: if the SMILES is a DIFFERENT stereoisomer from the crystal's
    # (1GPK: the CCD SMILES is the enantiomer), the RMSD does not measure
    # the protocol
    stereo_diff = stereo_differs(poses[0], ref)
    if stereo_diff:
        LOG.warning(
            "redock: the docked ligand and the reference are a different "
            "STEREOISOMER (InChI stereo layers: %s). The RMSD below does NOT "
            "measure the protocol: no pose can match the reference. Check "
            "the stereochemistry of --smiles against the crystal's (e.g. the "
            "CCD SMILES may be the enantiomer).",
            stereo_diff)

    affinities = _affinities(ctx)
    rows = []
    for i, pose in enumerate(poses, 1):
        try:
            # no superposition: both are in the receptor frame
            r = rdMolAlign.CalcRMS(pose, ref)
        except Exception as e:                   # pragma: no cover - defensive  # noqa: BLE001
            LOG.warning("redock: could not compare pose %d (%s)", i, e)
            continue
        rows.append({"pose": i, "rmsd": round(r, 3),
                     "afinidad": affinities.get(i)})
    if not rows:
        raise StageError("[redock] no pose could be compared with the "
                         "reference.")

    top = rows[0]
    best = min(rows, key=lambda f: f["rmsd"])
    top_hit = top["rmsd"] <= cutoff
    any_hit = best["rmsd"] <= cutoff

    LOG.info("-" * 68)
    for f in rows:
        mark = " <-- best" if f is best else ""
        LOG.info("redock: pose %-2d  RMSD %5.2f A  affinity %s%s",
                 f["pose"], f["rmsd"],
                 f"{f['afinidad']:.3f}" if f["afinidad"] is not None else "-",
                 mark)
    LOG.info("-" * 68)
    LOG.info("redock: pose 1 (the best by score) is %.2f A from the "
             "reference; the closest is #%d at %.2f A (cutoff %.1f A)",
             top["rmsd"], best["pose"], best["rmsd"], cutoff)

    if top_hit:
        LOG.info("redock: SUCCESS at pose 1. The protocol finds the known "
                 "pose again and ranks it first.")
    elif any_hit:
        LOG.warning(
            "redock: the protocol FINDS the correct pose (#%d, %.2f A) but "
            "does NOT rank it first: scoring prefers #1, which is %.2f A "
            "away. Searching well and scoring well are two different things, "
            "and the second is failing. Picking the pose by affinity here "
            "would pick the wrong one.",
            best["pose"], best["rmsd"], top["rmsd"])
    else:
        LOG.warning(
            "redock: does NOT reproduce the known pose (the closest is "
            "%.2f A away, cutoff %.1f A). Before trusting an unknown pose, "
            "check the box, the exhaustiveness and the ligand protonation.",
            best["rmsd"], cutoff)

    LOG.warning(
        "redock: this is SELF-DOCKING and a weak test: the box is centred on "
        "the ligand being searched for and the protein is in the "
        "conformation it adopted with that ligand inside. Success does not "
        "show it will succeed with a new ligand; failure does show it "
        "should not be trusted with one.")

    output = ctx.work / "redock.json"
    output.write_text(json.dumps({
        "referencia": source, "umbral_A": cutoff,
        "rmsd_pose1": top["rmsd"], "mejor_pose": best["pose"],
        "mejor_rmsd": best["rmsd"],
        "acierta_en_pose1": top_hit, "acierta_en_alguna": any_hit,
        "estereo_coincide": stereo_diff is None,
        "estereo_diferencia": stereo_diff,
        "poses": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    ctx.state.record("redock", inputs=[p.dock_out], outputs=[output],
                     extra={"rmsd_pose1": top["rmsd"],
                            "mejor_rmsd": best["rmsd"],
                            "mejor_pose": best["pose"],
                            "acierta_en_pose1": top_hit,
                            "umbral_A": cutoff})
    LOG.info("redock: details in %s", output.name)


def _affinities(ctx: Ctx) -> dict:
    for f in (ctx.paths.pose_table, ctx.paths.dock_energies):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        rows = d.get("rows") or d.get("poses") or d.get("affinities") or []
        out = {}
        for i, r in enumerate(rows, 1):
            # pose_table: rows {pose, affinity}; dock_energies: a list of
            # numbers in pose order (F115)
            out[r.get("pose", i) if isinstance(r, dict) else i] = (
                r.get("affinity") if isinstance(r, dict) else r)
        if out:
            return out
    return {}
