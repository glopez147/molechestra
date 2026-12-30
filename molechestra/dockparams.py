"""dockparams.py - docking parameter presets (Vina 1.2.x).

WHY THIS MODULE
---------------
The AutoDock Vina defaults (exhaustiveness=8, num_modes=9, energy_range=3) are
chosen for massive SCREENING, not for a result that gets published. For a
single complex that afterwards goes to 50 ns of MD it is worth spending more
search and, above all, MEASURING whether the search converges. This module
centralises that choice in named presets, so that the configuration ends up
documented in the paper and reproducible, and leaves everything modifiable from
the console.

WHAT THE LITERATURE SAYS (a summary of what fixes the numbers below)
--------------------------------------------------------------------
  * exhaustiveness: the default 8 is the minimum acceptable for screening. The
    docking power improves up to ~25 and above ~25-32 the improvement in RMSD is
    marginal while the cost grows linearly (Agarwal & Smith, Mol. Inf. 2023,
    42:e2200188; doi:10.1002/minf.202200188). Vina's own documentation
    recommends going up to 32 for "more consistent results" on difficult
    ligands. -> 32 is the reasonable cut-off; 8 is left as the screening preset.
  * INDEPENDENT REPETITIONS: this is the point most often overlooked. Vina is
    stochastic; a single run says nothing about whether the search converges.
    The recommended practice is to repeat the docking with different seeds and
    check that the best pose is reproduced (RMSD <= 2.0 A, the standard
    threshold for a correct pose) and that the score does not scatter. See the
    docking reproducibility review in J. Comput. Aided Mol. Des. 2026, 40:849
    (doi:10.1007/s10822-026-00849-8), which explicitly lists as the minimum
    report: receptor provenance, ligand states, engine+version, box
    coordinates, sampling settings, validation and artefacts.
    -> that is where `runs` in the presets and the convergence block that
    'dock' writes in dock_energies.json come from.
  * energy_range: CAREFUL, it is a trap of Vina's python API. Both `energies()`
    and `write_poses()` carry `energy_range=3.0` BY DEFAULT, so asking for 20
    poses silently returns only the ones falling within 3 kcal/mol of the best
    one. If the 20 are really wanted (to choose by reactive geometry and not by
    score, which is what molechestra does), it has to be RAISED. That is why the
    'publication' preset uses 4.0 and records it.
  * num_modes/poses: 9 is the default; 20 is the usual figure when the pose is
    chosen by a criterion of one's own (here: the reactive distance) and not by
    Vina's ranking.
  * min_rmsd: 1.0 A (default) separates the poses from one another; raising it
    gives a more diverse and less redundant set.
  * spacing: 0.375 A is the standard AutoDock grid spacing; it is not touched
    except for very large boxes.

The presets are NOT an opinion of molechestra about the chemistry: they are a
documented starting point. Everything is overridden from the console
(--exhaustiveness, --poses, --energy-range, --min-rmsd, --dock-runs, --spacing,
--seed, --sf) and whatever ends up effectively used is written to
dock_energies.json for the methods section.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from . import dockengines
from .errors import PreflightError

LOG = logging.getLogger("molechestra")

#: molechestra's default preset
DEFAULT_PRESET = "publication"


@dataclass
class DockParams:
    """Effective parameters of a docking run."""
    exhaustiveness: int = 32
    n_poses: int = 20
    energy_range: float = 4.0
    min_rmsd: float = 1.0
    runs: int = 3
    spacing: float = 0.375
    max_evals: int = 0          # 0 = no limit (exhaustiveness fixes it)
    sf: str = "vina"
    seed: int = 42
    preset: str = DEFAULT_PRESET
    # ---- engine (dockengines.py) ----
    #: 'vina-cpu' (default, python API) or 'vina-gpu' (OpenCL binary)
    engine: str = dockengines.DEFAULT_ENGINE
    #: vina-gpu only: docking lanes in parallel (upstream default)
    gpu_thread: int = dockengines.GPU_DEFAULT_THREAD
    #: vina-gpu only: MC iterations per lane; 0 = heuristic of the binary
    gpu_search_depth: int = 0
    #: vina-gpu only: box edge cap according to how the binary was compiled
    gpu_box_limit: float = dockengines.GPU_BOX_MAX_SMALL
    #: vina-gpu only: resolved path of the binary (does NOT go to the methods
    #: record)
    gpu_bin: str = ""
    #: vina-cpu only (F450): CPU threads Vina may use. 0 = the upstream
    #: default, which is "every core of the machine". It is a HARDWARE knob
    #: and not a parameter of the search: F237 measured the SAME list of 20
    #: poses with cpu = 0, 8, 16 and 24 over the same inputs.
    cpu: int = 0

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("gpu_bin", None)      # it is a path of the machine, not a parameter
        # F450: how many threads the machine lent is not a parameter of the
        # docking (F237: the pose list does not depend on it), and this record
        # is the key of everything fingerprinted before the flag existed.
        d.pop("cpu", None)
        if not dockengines.engine(d.get("engine")).gpu:
            for k in ("gpu_thread", "gpu_search_depth", "gpu_box_limit"):
                d.pop(k, None)
        else:
            # F221: `exhaustiveness` DOES NOT EXIST in Vina-GPU 2.1 (num_tasks =
            # 1 in its main.cpp). dock_energies.json is the METHODS record of
            # the stage: leaving the number there, next to "engine":
            # "vina-gpu", asserts in writing to the user that their
            # --exhaustiveness had an effect. The WARNING of _validate_gpu is
            # not enough: it dies in the terminal, the file stays.
            d.pop("exhaustiveness", None)
            d["exhaustiveness_note"] = EXHAUSTIVENESS_GPU_NOTE
        return d


#: What is written in place of the `exhaustiveness` number when the engine is
#: vina-gpu (F221). A single source of truth: it is used by
#: `DockParams.as_dict()` (dock_energies.json and dock_candidates.json) and by
#: the `extra` of `s05_dock`.
EXHAUSTIVENESS_GPU_NOTE = (
    "does not apply with the vina-gpu engine: AutoDock-Vina-GPU 2.1 has no "
    "such option (num_tasks = 1 in its main.cpp). The search effort is fixed "
    "by gpu_thread and gpu_search_depth.")

#: named presets. 'publication' is molechestra's default.
PRESETS: dict[str, dict] = {
    # Screening of many ligands: Vina's defaults. Fast, NOT publishable as a
    # single pose.
    "screen": {"exhaustiveness": 8, "n_poses": 9, "energy_range": 3.0, "min_rmsd": 1.0,
                   "runs": 1},
    # molechestra's default: a converged and measured search, for a complex that
    # afterwards goes to MD.
    "publication": {"exhaustiveness": 32, "n_poses": 20, "energy_range": 4.0,
                        "min_rmsd": 1.0, "runs": 3},
    # Flexible ligands / large cavities / disagreeing poses.
    "exhaustive": {"exhaustiveness": 64, "n_poses": 30, "energy_range": 5.0,
                       "min_rmsd": 1.0, "runs": 5},
    # Reproduces EXACTLY what molechestra ran before the presets existed (5G6R and
    # 3ZDN were prepared like this): a single run, implicit energy_range of
    # 3.0. It is here so those systems can be redone the same way.
    "legacy": {"exhaustiveness": 32, "n_poses": 20, "energy_range": 3.0,
                   "min_rmsd": 1.0, "runs": 1},
}

#: one line of why per preset (it goes to the log and to the JSON)
PRESET_NOTES = {
    "screen": "Vina defaults (exh=8): fast screening, not for a single "
              "publishable pose",
    "publication": "exh=32 (docking power plateau), 3 independent runs to "
                   "measure convergence, energy_range=4 so as not to truncate "
                   "the poses silently",
    "exhaustive": "exh=64 and 5 runs: flexible ligands or when the "
                  "'publication' runs do not converge",
    "legacy": "what molechestra ran before the presets (1 run, energy_range=3): "
              "only to reproduce old systems",
}

#: scoring functions molechestra can run with Vina 1.2. 'ad4' NO (F102): Vina does
#: not accept a rigid receptor with AD4 (it asks for autogrid4 maps) and aborts
#: the process from C++ in set_receptor.
SCORING = ("vina", "vinardo")


def resolve(args) -> DockParams:
    """Combine preset + console flags. The console ALWAYS wins.

    It is applied in this order:
      1. the preset (--dock-preset, default 'publication');
      2. each explicit flag the user has passed.
    """
    name = (getattr(args, "dock_preset", None) or DEFAULT_PRESET).lower()
    if name not in PRESETS:
        raise PreflightError(
            f"--dock-preset '{name}' does not exist. Options: "
            f"{', '.join(PRESETS)}.\n"
            "  " + "\n  ".join(f"{k}: {v}" for k, v in PRESET_NOTES.items()))

    params = DockParams(preset=name, **PRESETS[name])

    # ---- console overrides (only if they were passed) ----
    for attr, flag in (("exhaustiveness", "exhaustiveness"),
                       ("n_poses", "poses"),
                       ("energy_range", "energy_range"),
                       ("min_rmsd", "min_rmsd"),
                       ("runs", "dock_runs"),
                       ("spacing", "spacing"),
                       ("max_evals", "max_evals"),
                       ("seed", "seed")):
        val = getattr(args, flag, None)
        if val is not None:
            setattr(params, attr, val)
    sf = getattr(args, "sf", None)
    if sf:
        params.sf = str(sf).lower()

    # ---- --dock-cpu (F450): hardware, like --resp-cores. The presets do not
    # touch it either.
    cpu = getattr(args, "dock_cpu", None)
    if cpu is not None:
        params.cpu = int(cpu)

    # ---- engine (--dock-engine). The presets do NOT fix it: they are sampling
    # parameters, not hardware ones. The default is vina-cpu (dockengines.py).
    params.engine = dockengines.resolve_engine(args)
    for attr, flag in (("gpu_thread", "gpu_thread"),
                       ("gpu_search_depth", "gpu_search_depth"),
                       ("gpu_box_limit", "gpu_box_limit")):
        val = getattr(args, flag, None)
        if val is not None:
            setattr(params, attr, val)

    _validate(params)
    if dockengines.engine(params.engine).gpu:
        _validate_gpu(params, args)
    return params


def _validate_gpu(p: DockParams, args) -> None:
    """What only makes sense to check with the GPU engine.

    `exhaustiveness` DOES NOT exist in Vina-GPU 2.1 (the option is commented out
    in its main.cpp and num_tasks stays at 1): if somebody passed it by hand
    they have to be told, not ignored silently. The full why, and why NO mapping
    to --thread/--search_depth is invented, is in dockengines.py.
    """
    # F453: --extra-ligand with this engine aborts; --dock-cpu was swallowed
    # in silence. Same rule for both: nothing silent.
    if getattr(args, "dock_cpu", None) is not None:
        raise PreflightError(
            "--dock-cpu does nothing with --dock-engine vina-gpu: the thread "
            "cap is a parameter of the python API of Vina (CPU). The GPU "
            "binary has --gpu-thread, which is another thing (docking lanes "
            "on the GPU, not CPU threads).\n"
            "  Either drop --dock-cpu, or use --dock-engine vina-cpu "
            "(the default).")
    if getattr(args, "exhaustiveness", None) is not None:
        LOG.warning(
            "dock: --exhaustiveness %d DOES NOT APPLY with --dock-engine "
            "vina-gpu: that parameter does not exist in AutoDock-Vina-GPU 2.1 "
            "and there is no measured equivalence. The effort is fixed by "
            "--gpu-thread (%d) and --gpu-search-depth (%s). See dockengines.py.",
            p.exhaustiveness, p.gpu_thread,
            p.gpu_search_depth or "heuristic of the binary")
    dockengines.check_gpu_params(p)
    p.gpu_bin = str(dockengines.find_gpu_binary(
        getattr(args, "vina_gpu_bin", None)))
    dockengines.gpu_kernel_dir(Path(p.gpu_bin))


def _validate(p: DockParams) -> None:
    if p.sf == "ad4":
        raise PreflightError(
            "--sf ad4 cannot be used in molechestra: with AD4, Vina 1.2 does not "
            "accept a rigid receptor (it demands precomputed autogrid4 maps) "
            "and aborts the process in set_receptor (F102). "
            f"Options: {', '.join(SCORING)}.")
    if p.sf not in SCORING:
        raise PreflightError(
            f"--sf '{p.sf}' is not a scoring function of Vina 1.2. "
            f"Options: {', '.join(SCORING)}.")
    if p.exhaustiveness < 1:
        raise PreflightError("--exhaustiveness has to be >= 1.")
    if p.n_poses < 1:
        raise PreflightError("--poses has to be >= 1.")
    if p.runs < 1:
        raise PreflightError("--dock-runs has to be >= 1.")
    if p.energy_range <= 0:
        raise PreflightError("--energy-range has to be > 0 (kcal/mol).")
    if p.min_rmsd < 0:
        raise PreflightError("--min-rmsd cannot be negative.")
    if p.spacing <= 0:
        raise PreflightError("--spacing has to be > 0 (A).")
    if p.cpu < 0:
        raise PreflightError(
            "--dock-cpu cannot be negative: it is how many CPU threads Vina "
            "may use (0 = every core of the machine, the upstream default).")

    if p.exhaustiveness < 8:
        LOG.warning("dock: exhaustiveness=%d is below Vina's default (8). The "
                    "search is going to be unreliable.", p.exhaustiveness)
    if p.runs == 1 and p.preset != "legacy":
        LOG.warning("dock: --dock-runs 1 -> it cannot be measured whether the "
                    "search converges. For a publishable result use >= 3.")


def run_seeds(p: DockParams) -> list[int]:
    """Seeds of the independent runs.

    The first one is the seed that was asked for (so a single run reproduces
    exactly the usual thing with --seed 42); the others are derived
    deterministically, so the whole set is reproducible."""
    return [p.seed + i * 7919 for i in range(p.runs)]


def describe(p: DockParams) -> str:
    """Line for the log / the methods section."""
    effort = (f"exhaustiveness={p.exhaustiveness}"
              if dockengines.engine(p.engine).exhaustiveness
              else f"thread={p.gpu_thread} search_depth="
                   f"{p.gpu_search_depth or 'heuristic'}")
    return (f"engine={p.engine} | preset={p.preset} | sf={p.sf} | {effort} "
            f"| poses={p.n_poses} | energy_range={p.energy_range} kcal/mol "
            f"| min_rmsd={p.min_rmsd} A | runs={p.runs} "
            f"| grid={p.spacing} A | seed={p.seed}")


# --------------------------------------------------------------------------- #
# Convergence between independent runs                                         #
# --------------------------------------------------------------------------- #

#: RMSD (A) below which two poses are taken to be the same one.
#: 2.0 A is the standard "correct pose" threshold in docking validation.
POSE_SAME_RMSD = 2.0

#: score spread (kcal/mol) above which the search did not converge
SCORE_SPREAD_MAX = 0.5


def convergence(runs: list[dict]) -> dict:
    """Summarise whether several independent runs found the same solution.

    `runs` = [{"seed": int, "best_affinity": float, "top_coords": [[x,y,z],...]}]
    The coordinates are those of the HEAVY atoms of the best pose, in pdbqt
    order (which is the same in every run: same ligand, same torsion tree), so a
    direct RMSD without reordering is valid.

    Returns the verdict + the numbers that have to be reported.
    """
    scores = [r["best_affinity"] for r in runs]
    out: dict = {
        "n_runs": len(runs),
        "seeds": [r.get("seed") for r in runs],
        "best_affinities": scores,
        "best_affinity": min(scores),
        "score_spread": round(max(scores) - min(scores), 3),
        "score_mean": round(sum(scores) / len(scores), 3),
    }
    if len(runs) == 1:
        out["converged"] = None
        out["verdict"] = ("a single run: convergence was not measured "
                          "(--dock-runs >= 3 to measure it)")
        return out

    # RMSD of each top pose against the one of the best-scoring run
    ref = min(runs, key=lambda r: r["best_affinity"])
    rmsds = []
    per_ligand = []
    for r in runs:
        if r is ref:
            continue
        # F451/F452: with --extra-ligand the pose is the pose OF THE SET, so
        # every molecule has to be compared -but each one against the same
        # threshold, not pooled into one average that dilutes the one that
        # moved (see `pose_rmsd_per_ligand`).
        by_lig = pose_rmsd_per_ligand(ref, r)
        if by_lig:
            per_ligand.append({k: round(v, 3) for k, v in by_lig.items()})
            rmsds.append(round(max(by_lig.values()), 3))
            continue
        d = pose_rmsd(ref.get("top_coords"), r.get("top_coords"))
        if d is not None:
            rmsds.append(round(d, 3))
    if per_ligand:
        out["top_pose_rmsd_per_ligand"] = per_ligand
    out["top_pose_rmsd_vs_best"] = rmsds
    out["max_top_pose_rmsd"] = max(rmsds) if rmsds else None

    n_same = sum(1 for d in rmsds if d <= POSE_SAME_RMSD)
    out["runs_same_pose"] = n_same + 1           # + the reference one
    out["score_spread_max"] = SCORE_SPREAD_MAX
    out["pose_same_rmsd"] = POSE_SAME_RMSD

    pose_ok = bool(rmsds) and max(rmsds) <= POSE_SAME_RMSD
    score_ok = out["score_spread"] <= SCORE_SPREAD_MAX
    out["converged"] = bool(pose_ok and score_ok)
    if out["converged"]:
        out["verdict"] = (
            f"CONVERGES: the {len(runs)} runs give the same pose "
            f"(max RMSD {out['max_top_pose_rmsd']} A <= {POSE_SAME_RMSD}) and "
            f"the score varies {out['score_spread']} kcal/mol "
            f"(<= {SCORE_SPREAD_MAX})")
    else:
        reasons = []
        if not pose_ok:
            reasons.append(
                f"the top poses differ by up to {out['max_top_pose_rmsd']} A "
                f"(> {POSE_SAME_RMSD}): only {out['runs_same_pose']}/{len(runs)} "
                f"runs agree")
        if not score_ok:
            reasons.append(f"the score varies {out['score_spread']} kcal/mol "
                           f"(> {SCORE_SPREAD_MAX})")
        out["verdict"] = (
            "DOES NOT CONVERGE: " + "; ".join(reasons) +
            ". Raise --exhaustiveness (or --dock-preset exhaustive), check the "
            "size of the box, and look at the poses by hand before taking this "
            "to MD.")
    return out


def pose_rmsd_per_ligand(ref: dict, other: dict) -> dict:
    """{RESNAME: RMSD} between the top poses of two runs, ONE RMSD PER LIGAND.

    Empty when the runs carry no `top_coords_per_ligand`, which is every
    single-ligand run: there the caller keeps using `pose_rmsd` on
    `top_coords` and nothing changes.

    F452: the verdict compares each of these against the SAME
    `POSE_SAME_RMSD`. Pooling the atoms of the whole set into one RMSD would
    be an average, and an average hides the molecule that moved behind the one
    that did not -in exact proportion to how many atoms each one has.
    """
    ga = ref.get("top_coords_per_ligand")
    gb = other.get("top_coords_per_ligand")
    if not ga or not gb or len(ga) != len(gb):
        return {}
    out: dict = {}
    for (name_a, ca), (name_b, cb) in zip(ga, gb):
        if str(name_a).upper() != str(name_b).upper():
            return {}                 # another set: not comparable
        d = pose_rmsd(ca, cb)
        if d is None:
            return {}
        out[str(name_a).upper()] = d
    return out


def pose_rmsd(a, b) -> float | None:
    """Direct positional RMSD (without superposing or reordering) between two
    lists of coordinates. None if they are not comparable."""
    import math

    if not a or not b or len(a) != len(b):
        return None
    s = 0.0
    for (x1, y1, z1), (x2, y2, z2) in zip(a, b):
        s += (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2
    return math.sqrt(s / len(a))


def heavy_coords_first_pose(pdbqt_text: str) -> list[list[float]]:
    """Coordinates of the heavy atoms of the FIRST model of a pose pdbqt.

    It is used to compare the best pose between independent runs. The hydrogens
    (pdbqt type 'H'/'HD') are ignored: in a pdbqt the non-polar ones are gone
    already and the polar ones add nothing to the comparison."""
    coords: list[list[float]] = []
    for line in pdbqt_text.splitlines():
        if line.startswith("MODEL") and coords:
            break
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        kind = line[77:79].strip().upper() if len(line) > 77 else ""
        if kind in ("H", "HD", "HS"):
            continue
        try:
            coords.append([float(line[30:38]), float(line[38:46]),
                           float(line[46:54])])
        except ValueError:
            continue
    return coords
