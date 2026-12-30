"""context.py - shared context passed to every stage."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from .errors import PreflightError
from .paths import Paths
from .state import State

LOG = logging.getLogger("molechestra")

#: stages that exist only for the ligand: with --no-ligand they are skipped (F165)
LIGAND_STAGES = ("ligprep", "recprep", "dock", "placepose")

#: flags that only make sense with a ligand. With --no-ligand they abort: if
#: someone asks for a reaction or a pose, they do not want a bare protein.
FLAGS_NEEDING_LIGAND = {
    "smiles": "--smiles", "reaction": "--reaction",
    "catalytic_residue": "--catalytic-residue",
    "lig_reactive": "--lig-reactive", "ref_pdb": "--ref-pdb",
    "charge": "--charge", "n_lig_copies": "--n-lig-copies",
    "use_pose": "--use-pose", "review_pose": "--review-pose",
    "select_by": "--select-by",
}

#: docking or ligand-preparation flags. With --no-ligand they change nothing:
#: a warning says they are ignored (they may come from a shared --config).
FLAGS_IGNORED_WITHOUT_LIGAND = {
    "dock_preset": "--dock-preset", "exhaustiveness": "--exhaustiveness",
    "dock_engine": "--dock-engine", "vina_gpu_bin": "--vina-gpu-bin",
    "gpu_thread": "--gpu-thread", "gpu_search_depth": "--gpu-search-depth",
    "gpu_box_limit": "--gpu-box-limit",
    "poses": "--poses", "energy_range": "--energy-range",
    "min_rmsd": "--min-rmsd", "dock_runs": "--dock-runs",
    "spacing": "--spacing", "max_evals": "--max-evals", "seed": "--seed",
    "sf": "--sf", "box": "--box", "pockets": "--pockets",
    "pocket_pad": "--pocket-pad", "pocket_min_score": "--pocket-min-score",
    "review_pocket": "--review-pocket",
    "no_check_protonation": "--no-check-protonation",
    "no_struct_cache": "--no-struct-cache",
    "refresh_struct": "--refresh-struct",
    "cof_reactive": "--cof-reactive", "center_atom": "--center-atom",
    "dock_waters": "--dock-waters",
}

#: of the ones above, those that ARE used if a centre is requested with
#: --center-on (fpocket and the box end up in center.json) (F168)
CENTER_FLAGS = {"box", "pockets", "pocket_pad", "pocket_min_score",
                    "review_pocket", "center_atom"}


@dataclass
class Ctx:
    args: object          # argparse.Namespace with the whole config
    paths: Paths
    state: State
    work: Path


def is_apo(args) -> bool:
    """True if the system has NO cofactor, **according to the flags**.

    Explicit with --no-cofactor; implicit if --cofactor-resname was not given
    (there is nothing to separate from the structure). In apo mode the active
    site is located with fpocket (--center-on pocket) or with a hand-made box
    (--center-on xyz), and the recprep/assemble/tleap stages leave out the
    cofactor.

    CAREFUL: use only where there is NO state on disk yet (the 'separate'
    stage and preflight). For later stages use `has_cofactor(ctx)`, which
    looks at the work dir: the subcommands are independent and re-entering a
    stage without repeating --cofactor-resname must NOT turn a holo system
    into an apo one.
    """
    if getattr(args, "no_cofactor", False):
        return True
    return not getattr(args, "cofactor_resname", None)


def has_cofactor(ctx) -> bool:
    """True if THIS system has a cofactor, looking at the state on disk first.

    Priority:
      1. explicit --no-cofactor -> no cofactor (the user decides);
      2. cof_chains.json from 'separate' -> the truth of the work dir (empty
         list = apo mode, list with chains = holo);
      3. if that file does not exist (the run entered at an intermediate stage
         without having run 'separate'), fall back to the flags.

    It exists so that `molechestra placepose -o work` without repeating
    --cofactor-resname does not silently change the pose criterion
    (productive distance -> affinity).
    """
    args = ctx.args
    if getattr(args, "no_cofactor", False):
        return False
    f = ctx.paths.cof_chains_json()
    if f.exists():
        try:
            return bool(json.loads(f.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass          # unreadable file -> decide with the flags
    return bool(getattr(args, "cofactor_resname", None))


# --------------------------------------------------------------------------- #
# Protein alone (--no-ligand, F165)                                            #
# --------------------------------------------------------------------------- #
def no_ligand(ctx) -> bool:
    """True if THIS system is built without a ligand (protein alone).

    Priority, as in `has_cofactor`:
      1. explicit --no-ligand -> no ligand;
      2. explicit --smiles    -> with a ligand;
      3. if neither is given, whatever `state.json` recorded (meta
         `no_ligand`), so that re-entering a stage without repeating the flag
         does not change the system.
    Both flags together abort. This also happens on re-entry: `cli.inherit_args`
    brings back the one that already ran, and switching mode is a different
    system.
    """
    a = ctx.args
    flag = bool(getattr(a, "no_ligand", False))
    smiles = getattr(a, "smiles", None)
    if flag and smiles:
        raise PreflightError(
            "--no-ligand and --smiles contradict each other: either the "
            "system carries the SMILES ligand or it is a protein alone.\n"
            "  If you are re-entering a system that is already built, one of "
            "the two may come from state.json: switching mode is a DIFFERENT "
            "system, prepare it from scratch in another -o.")
    st = getattr(ctx, "state", None)
    meta = (getattr(st, "data", None) or {}).get("meta") or {}
    if smiles and meta.get("no_ligand"):
        # F168: --smiles on a work dir that was already built without a ligand
        # (center.json has no box, methods would say "no ligand")
        raise PreflightError(
            "--smiles on a system that was already built without a ligand "
            "(meta.no_ligand in state.json): switching mode is a DIFFERENT "
            "system, prepare it from scratch in another -o.")
    if flag:
        return True
    if smiles:
        return False
    return bool(meta.get("no_ligand"))


def check_no_ligand(ctx) -> None:
    """In a system without a ligand (flag or state.json), abort if things that
    need a ligand are requested, and warn about the ones that will be
    ignored. Runs before any stage, after inheriting the arguments (F168)."""
    if not no_ligand(ctx):
        return
    args = ctx.args
    bad = []
    for dest, flag in FLAGS_NEEDING_LIGAND.items():
        v = getattr(args, dest, None)
        if dest == "n_lig_copies" and v == 0:
            continue                   # redundant, but it says the same thing
        if v not in (None, False, ""):
            bad.append(f"{flag} {v}" if v is not True else flag)
    if bad:
        raise PreflightError(
            "--no-ligand (protein alone) cannot be combined with options that "
            f"need a ligand: {', '.join(bad)}.\n"
            "  Without a ligand there is no SMILES, docking, pose, reactive "
            "pair or NAC criterion. Remove those options, or remove "
            "--no-ligand and pass --smiles.")
    with_centre = bool(getattr(args, "center_on", None))
    ignored = [flag for dest, flag in FLAGS_IGNORED_WITHOUT_LIGAND.items()
               if getattr(args, dest, None) not in (None, False, "")
               and not (with_centre and dest in CENTER_FLAGS)]
    if ignored:
        LOG.warning("--no-ligand: there is no docking and no ligand to "
                    "prepare; ignoring: %s", ", ".join(ignored))


def ligand_copies(ctx) -> int:
    """How many copies of the ligand the system carries: 0 without a ligand,
    otherwise --n-lig-copies (default 1).

    Before, 'assemble' and 'validate' did `n_lig_copies or 1`, so
    `--n-lig-copies 0` silently became 1 (F165)."""
    if no_ligand(ctx):
        return 0
    n = getattr(ctx.args, "n_lig_copies", None)
    if n is None:
        return 1
    if int(n) < 1:
        raise PreflightError(
            f"--n-lig-copies {n}: it must be >= 1.\n"
            "  For a system WITHOUT a ligand (protein alone) use --no-ligand: "
            "ligprep/recprep/dock/placepose are skipped and 'validate' "
            "expects 0 copies.")
    return int(n)
