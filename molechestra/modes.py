"""'modes' subcommand: how many DISTINCT binding modes the docking left.

Vina returns 20 poses, but that does not mean 20 binding modes: often they
are the same pose shifted by half an angstrom. The question this subcommand
answers is how many there really are, and it feeds what comes next: seeding
each replica from a different mode instead of all three from the same pose.

Why it matters, with the 3ZDN case in mind: as measured in §12.6, the MEAN
orientation of the substrate is not productive, so running longer on the same
pose just gives the same non-result more times, with a smaller error bar.
Seeding from different modes is the only thing that changes the question.

Two implementation decisions make the number mean something:

* **RMSD is computed WITH symmetry and WITHOUT superposition.** With symmetry
  because a phenyl rotated 180 degrees is the same pose, and an atom-order
  RMSD would count it as different (`rdMolAlign.CalcRMS` does the matching).
  Without superposition because the poses are already in the receptor frame:
  aligning them before comparing would measure the shape of the molecule, not
  where it sits.
* **Leader clustering**, not hierarchical: take the best-scoring pose not yet
  assigned, absorb everything within the cutoff, and repeat. It is
  deterministic, and each mode's representative is, by construction, its best
  pose, which is the one you would want to seed from.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .context import Ctx
from .errors import PreflightError, StageError
from .shell import make_executable

LOG = logging.getLogger("molechestra")

#: Two poses closer than this (A, symmetry-aware RMSD) are the same mode. 2.0 A
#: is the usual criterion in docking validation, the same one used to decide
#: whether a redocking "succeeded".
MODE_CUTOFF = 2.0


# --------------------------------------------------------------------------- #
# Clustering (pure, testable without RDKit)                                    #
# --------------------------------------------------------------------------- #
def leader_clustering(rmsd, order, cutoff: float = MODE_CUTOFF
                      ) -> list[list[int]]:
    """Group indices by proximity. `order` is the visiting order (best first).

    Returns a list of groups; the FIRST element of each group is its
    representative, which, coming from `order`, is the best pose of the mode.

    It is O(n^2) on purpose: with 20 poses that is nothing, and a cleverer
    algorithm would be harder to audit."""
    assigned: set[int] = set()
    groups: list[list[int]] = []
    for i in order:
        if i in assigned:
            continue
        group = [i]
        assigned.add(i)
        for j in order:
            if j in assigned:
                continue
            if rmsd[i][j] <= cutoff:
                group.append(j)
                assigned.add(j)
        groups.append(group)
    return groups


def _rmsd_matrix(poses) -> list[list[float]]:
    """Pairwise RMSD, symmetry-aware and without superposition."""
    from rdkit.Chem import rdMolAlign

    n = len(poses)
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            try:
                # CalcRMS (not GetBestRMS): it accounts for symmetry but does
                # NOT align. The poses are already in the receptor frame.
                v = rdMolAlign.CalcRMS(poses[i], poses[j])
            except Exception:                    # pragma: no cover - defensive  # noqa: BLE001
                v = float("inf")
            m[i][j] = m[j][i] = v
    return m


# --------------------------------------------------------------------------- #
# Subcommand                                                                   #
# --------------------------------------------------------------------------- #
def modes_cmd(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    cutoff = float(getattr(a, "mode_cutoff", None) or MODE_CUTOFF)

    if not p.dock_out.exists():
        raise PreflightError(
            f"[modes] cannot find the docking poses ({p.dock_out}).\n"
            "  Run 'molechestra dock' first (or 'molechestra all').")

    from .s07_placepose import _load_poses
    poses = _load_poses(p.dock_out)
    if not poses:
        raise StageError(
            f"[modes] could not rebuild any pose from {p.dock_out.name}.")

    table = _table(ctx)
    affinities = {r["pose"]: r.get("affinity") for r in table}
    distances = {r["pose"]: r.get("dist_reactive") for r in table}

    LOG.info("modes: %d poses; clustering by symmetry-aware RMSD "
             "(cutoff %.1f A)", len(poses), cutoff)
    rmsd = _rmsd_matrix(poses)
    # visit by affinity: each mode's representative is its best pose
    order = sorted(range(len(poses)),
                   key=lambda i: (affinities.get(i + 1) if
                                  affinities.get(i + 1) is not None else 1e9))
    groups = leader_clustering(rmsd, order, cutoff)

    modes = []
    for k, g in enumerate(groups, 1):
        rep = g[0] + 1
        population = len(g)
        affs = [affinities.get(i + 1) for i in g
                if affinities.get(i + 1) is not None]
        with_d = [(distances[i + 1], i + 1) for i in g
                  if distances.get(i + 1) is not None]
        # Within a mode the poses are closer than the cutoff to each other,
        # but the best-scoring one need not have the best geometry. The seed
        # is the one with the best GEOMETRY: Vina's score knows nothing about
        # the reaction, and it is the reactive distance that decides whether
        # the MD can say anything about the mechanism.
        best_geo = min(with_d)[1] if with_d else None
        modes.append({
            "modo": k,
            "representante": rep,
            "sembrar": best_geo or rep,
            "poses": sorted(i + 1 for i in g),
            "n_poses": population,
            "afinidad": round(min(affs), 3) if affs else None,
            "dist_reactiva": round(min(with_d)[0], 3) if with_d else None,
            "rmsd_al_mejor": round(rmsd[groups[0][0]][g[0]], 2),
        })

    _log_modes(modes, len(poses), cutoff, rmsd)
    script = _script(ctx, modes)

    output = ctx.work / "binding_modes.json"
    output.write_text(json.dumps(
        {"cutoff_A": cutoff, "n_poses": len(poses), "n_modos": len(modes),
         "modos": modes,
         "rmsd": [[round(v, 2) for v in row] for row in rmsd]},
        indent=2, ensure_ascii=False), encoding="utf-8")

    ctx.state.record("modes", inputs=[p.dock_out],
                     outputs=[output] + ([script] if script else []),
                     extra={"n_poses": len(poses), "n_modos": len(modes),
                            "cutoff_A": cutoff,
                            "representantes": [m["representante"]
                                               for m in modes]})
    LOG.info("modes: details in %s", output.name)


def _table(ctx: Ctx) -> list[dict]:
    """The rows of pose_table.json (affinity and reactive distance per pose)."""
    try:
        d = json.loads(ctx.paths.pose_table.read_text(encoding="utf-8"))
        return d.get("rows") or []
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    # placepose has not run: at least the docking affinities
    try:
        d = json.loads(ctx.paths.dock_energies.read_text(encoding="utf-8"))
        rows = d.get("poses") or d.get("rows") or []
        return [{"pose": i + 1, "affinity": r.get("affinity")}
                for i, r in enumerate(rows)]
    except (OSError, json.JSONDecodeError, AttributeError):
        LOG.warning("modes: no affinities found (neither pose_table.json nor "
                    "dock_energies.json); clustering anyway, but the modes "
                    "are ordered as the poses are.")
        return []


def _log_modes(modes, n_poses, cutoff, rmsd) -> None:
    LOG.info("-" * 68)
    LOG.info("modes: %d pose(s) -> %d distinct binding mode(s)",
             n_poses, len(modes))
    for m in modes:
        d = (f", reactive dist. {m['dist_reactiva']} A"
             if m["dist_reactiva"] is not None else "")
        LOG.info("modes: mode %d -> pose #%-2d  %d/%d poses  "
                 "affinity %s kcal/mol%s  (RMSD to mode 1: %.1f A)",
                 m["modo"], m["representante"], m["n_poses"], n_poses,
                 m["afinidad"], d, m["rmsd_al_mejor"])
    LOG.info("-" * 68)

    if len(modes) == 1:
        LOG.warning(
            "modes: the %d poses are a SINGLE binding mode (all within "
            "%.1f A of each other). Seeding replicas from different poses "
            "adds nothing here: they are the same. If the geometry is not "
            "productive, the problem lies in the docking or the site, not in "
            "which pose you picked.", n_poses, cutoff)
        return

    LOG.info(
        "modes: seeding each replica from a different mode explores %d "
        "hypotheses instead of one. With every replica from the same pose, "
        "the spread you measure is that of the thermostat, not of the "
        "binding mode.", len(modes))

    # the most productive mode is not always the best-scoring one: worth
    # saying when it happens, because that is when Vina's ranking misleads
    with_d = [m for m in modes if m["dist_reactiva"] is not None]
    if len(with_d) > 1:
        best_aff = min(with_d, key=lambda m: m["afinidad"]
                       if m["afinidad"] is not None else 1e9)
        best_d = min(with_d, key=lambda m: m["dist_reactiva"])
        if best_aff["modo"] != best_d["modo"]:
            LOG.warning(
                "modes: the BEST-SCORING mode (%d, %s kcal/mol) is not the "
                "one with the most productive geometry (%d, %s A). Vina's "
                "score knows nothing about your reaction: do not discard mode "
                "%d for ranking lower.",
                best_aff["modo"], best_aff["afinidad"],
                best_d["modo"], best_d["dist_reactiva"], best_d["modo"])


def _choose(modes: list[dict], top: int) -> list[dict]:
    """The `top` modes worth seeding from, plus a warning if one with better
    geometry than the chosen ones was left out."""
    chosen = modes[:top]
    if len(modes) <= top:
        return chosen
    left_out = [m for m in modes[top:] if m["dist_reactiva"] is not None]
    kept = [m["dist_reactiva"] for m in chosen
            if m["dist_reactiva"] is not None]
    LOG.info("modes: the script uses the %d best-scoring modes (out of %d). "
             "Raise --top-modes to explore more.", top, len(modes))
    if left_out and kept:
        best_left_out = min(left_out, key=lambda m: m["dist_reactiva"])
        if best_left_out["dist_reactiva"] < min(kept):
            LOG.warning(
                "modes: mode %d was LEFT OUT of the script by score, but it "
                "has the best reactive geometry of all (%s A against %s A for "
                "the best chosen one). Consider adding it by hand: "
                "--use-pose %d.",
                best_left_out["modo"], best_left_out["dist_reactiva"],
                min(kept), best_left_out["sembrar"])
    return chosen


def _script(ctx: Ctx, modes: list[dict]) -> Path | None:
    """Script that prepares one system per mode, REUSING this docking.

    It does not run by itself: each mode is a whole system (solvation + MD),
    that is, hours of GPU. It is written out so it can be reviewed first.

    The key point is that it does NOT dock again. It copies this system and
    starts at `placepose` with `--use-pose K`. If it re-docked, pose K of the
    new system need not be the pose K just analysed (Vina depends on the seed
    and on thread ordering), and each mode would start from a pose other than
    the chosen one without anything warning about it. Besides, the six
    dockings it saves were already done."""
    if len(modes) < 2 or getattr(ctx.args, "no_script", False):
        return None
    modes = _choose(modes, int(getattr(ctx.args, "top_modes", None) or 3))
    work = Path(ctx.args.output or ctx.work)
    base = work.name
    parent = work.parent
    target = (lambda n: str(parent / n) if parent.name else n)

    L = ["#!/usr/bin/env bash",
         "# One system per BINDING MODE (generated by 'molechestra modes').",
         "#",
         "# Each mode is a different hypothesis of how the ligand binds, not",
         "# a replica of the same one. The prepared system is copied and",
         "# started at 'placepose' with the mode's pose: this reuses THIS",
         "# docking, and pose K is exactly the one 'molechestra modes' analysed.",
         "# Docking again could return the poses in a different order.",
         "#",
         "# Review this before launching it: each mode is a whole system.",
         "set -euo pipefail",
         "",
         f'SOURCE="{work}"', ""]

    for m in modes:
        dst = target(f"{base}_m{m['modo']}")
        geo = (f", reactive dist. {m['dist_reactiva']} A"
               if m["dist_reactiva"] is not None else "")
        L += [(f"# --- mode {m['modo']}: pose #{m['sembrar']}, "
              f"{m['n_poses']} pose(s), affinity {m['afinidad']} kcal/mol"
              f"{geo} ---"),
              f'D="{dst}"',
              'rm -rf "$D"; mkdir -p "$D"',
              "# copy what is prepared (structure, docking, parameters) and",
              "# NOT the heavy part (replicas, trajectories, analysis) NOR the",
              "# source topology or minimisation: run_replicas.sh would pick",
              "# those up and simulate the original pose instead of the mode's",
              'find "$SOURCE" -maxdepth 1 -type f \\',
              "    ! -name '*.prmtop' ! -name '*.prmtop.*' ! -name '*.inpcrd' \\",
              "    ! -name '*.parm7' ! -name '*.rst7' ! -name '*.nc' \\",
              "    ! -name 'mini*.rst' ! -name 'mini*.out' ! -name 'mini*.mdinfo' \\",
              "    ! -name 'run_replicas.sh' ! -name 'run_modes.sh' \\",
              "    ! -name 'correr_modos.sh' ! -name 'mden' \\",
              '    -exec cp {} "$D"/ \\;',
              'molechestra all --from placepose --force -o "$D" \\',
              f"    --use-pose {m['sembrar']} \\"]
        extra = _original_arguments(ctx)
        L += [f"    {x} \\" for x in extra]
        L[-1] = L[-1].rstrip(" \\")
        L.append("")

    L += ["# And then, one MD per mode (in series: there is a single GPU):",
          "#"]
    for m in modes:
        d = target(f"{base}_m{m['modo']}")
        L.append(f"#   molechestra run -o {d} --systems {d}")
    L += ["#",
          "# When analysing, compare the modes AGAINST EACH OTHER with their",
          "# error bars (molechestra analyze computes them). If one mode's %NAC",
          "# stands apart from the others, that is a prediction; if they all",
          "# overlap, this level of theory cannot tell which mode is the",
          "# productive one, and that is a result too.", ""]

    dst = ctx.work / "run_modes.sh"
    dst.write_text("\n".join(L), encoding="utf-8", newline="\n")
    make_executable(dst)
    LOG.info("modes: script with one system per mode -> %s (reuses this "
             "docking; review it before running it)", dst.name)
    return dst


#: state.json arguments that must be repeated to prepare the same system:
#: (stage, dest). The flag is NOT written here: it is taken from the parser of
#: `molechestra all` (F349: a hand-written "--salt" was ambiguous for argparse,
#: which has --salt-mM/--salt-cation/--salt-anion, and run_modes.sh died).
REPEAT = (
    # Only what is needed from 'placepose' onwards: everything earlier comes
    # in the copied files. Repeating --structure or --smiles here would invite
    # a mismatch with what was copied.
    ("separate", "cofactor_resname"),
    ("param", "cofactor_lib_resname"),
    ("placepose", "cof_reactive"),
    ("placepose", "lig_reactive"),
    ("tleap", "protein_ff"),
    ("tleap", "water"),
    ("tleap", "buffer"),
    ("tleap", "salt_mM"),
)


def _flags_of_all() -> dict[str, str]:
    """dest -> the main option string of `molechestra all` (the first long one)."""
    from .cli import build_parser          # late: cli imports the stages
    parser = build_parser()
    sub = next(act for act in parser._actions
               if act.__class__.__name__ == "_SubParsersAction")
    out: dict[str, str] = {}
    for act in sub.choices["all"]._actions:
        longs = [o for o in act.option_strings if o.startswith("--")]
        if longs and act.dest not in out:
            out[act.dest] = longs[0]
    return out


def _original_arguments(ctx: Ctx) -> list[str]:
    """The arguments THIS system was prepared with, so they can be repeated.

    They come from state.json and not from the defaults: if the system was
    built with another water model or another pH, the script has to say so,
    or the modes would not be comparable with each other."""
    try:
        stages = (ctx.state.data.get("stages") or {})
    except AttributeError:                       # pragma: no cover - defensive
        stages = {}
    out = []
    flags = _flags_of_all()
    for stage, key in REPEAT:
        v = (stages.get(stage, {}).get("args") or {}).get(key)
        if v in (None, "", "None", "False"):
            continue
        flag = flags.get(key)
        if flag is None:                   # the parser no longer has it
            raise StageError(
                f"[modes] '{key}' (stage {stage}) has no flag in 'molechestra "
                "all': REPEAT in modes.py is out of date with cli.py.")
        if v == "True":
            out.append(flag)
        else:
            out.append(f"{flag} '{v}'" if " " in str(v) or "@" in str(v)
                       else f"{flag} {v}")
    if not out:
        out.append("# [TO FILL IN: the preparation arguments; they were not "
                   "in state.json]")
    return out
