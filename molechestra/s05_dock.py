"""Stage 5 - Docking with AutoDock Vina (spec §5.5).

  v = Vina(sf_name='vina', seed=42, verbosity=1)
  v.set_receptor('receptor.pdbqt'); v.set_ligand_from_file('lig.pdbqt')
  v.compute_vina_maps(center=<centre>, box_size=[20,20,20], spacing=0.375)
  v.dock(exhaustiveness=32, n_poses=20, min_rmsd=1.0)
  v.write_poses('dock_out.pdbqt', n_poses=20, energy_range=4.0)

PARAMETERS: they are no longer written here. `dockparams.py` fixes them with
named presets ('screen' / 'publication' (default) / 'exhaustive' / 'legacy'),
with the why of each number and the citation, and ALL of them can be overridden
from the console (--dock-preset, --exhaustiveness, --poses, --energy-range,
--min-rmsd, --dock-runs, --spacing, --max-evals, --seed, --sf).

INDEPENDENT RUNS: Vina is stochastic, so the default preset runs the docking
`runs` times with different seeds and MEASURES whether it converges (the best
pose is reproduced within 2.0 A and the score does not scatter more than
0.5 kcal/mol). The verdict is left in dock_energies.json["convergence"]: it is
what has to be reported in a paper, and it is what warns that the pose going to
MD is not to be trusted.

MULTI-CAVITY: if 'separate' left more than one candidate box in center.json
(--center-on pocket --pockets 2, that is, a protein without a cofactor and
fpocket proposing the two most likely cavities), the docking is run in EACH one
and the one giving the best affinity is chosen; the poses of each cavity are
saved separately (dock_out_pocket<rank>.pdbqt) and the comparison in
dock_candidates.json.

Vina IGNORES partial charges; what matters is the atom type (donor/acceptor).
The API runs in-process; its output (verbosity=1) flows live to the console.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import sys
from pathlib import Path

from . import dockengines, dockparams
from .context import Ctx
from .defaults import value
from .errors import PreflightError, StageError
from .preflight import check_files
from .shell import copy_file

LOG = logging.getLogger("molechestra")

#: docking box, in A (F413: the registry; a LIST of its own, so that
#: nobody mutates the default of the whole process)
DEFAULT_BOX = list(value("box"))


def _parse_box(box: str | None) -> list[float] | None:
    if not box:
        return None
    try:
        vals = [float(v) for v in str(box).split(",")]
        assert len(vals) == 3
        return vals
    except (ValueError, AssertionError):
        raise PreflightError("--box must be 'X,Y,Z' (A), e.g. 20,20,20")


def _candidates(center_data: dict) -> list[dict]:
    """Read the candidate boxes from center.json (compatible with the old
    single-box format)."""
    cands = center_data.get("candidates")
    if cands:
        return cands
    return [{"rank": 1, "center": center_data["center"],
             "box": center_data.get("box"),
             "source": center_data.get("source", "center.json")}]


def dock(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    check_files([
        (p.receptor_pdbqt, "receptor.pdbqt (output of 'recprep')"),
        (p.lig_pdbqt, "lig.pdbqt (output of 'ligprep')"),
        (p.center_json, "center.json (output of 'separate')"),
    ])

    data = json.loads(p.center_json.read_text())
    cands = _candidates(data)
    box_cli = _parse_box(getattr(a, "box", None))

    # Parameters: preset + console overrides (see dockparams.py).
    dp = dockparams.resolve(a)
    # --flex-residues (opt-in): which receptor Vina is given. With no flexible
    # residues this is None and absolutely nothing changes.
    flex_pair = _flex_pair(ctx, dp)
    # --extra-ligand (opt-in): more molecules in the same box
    extras = _extra_ligands(ctx, dp)
    if extras and flex_pair is not None:
        raise PreflightError(
            "--extra-ligand together with --flex-residues is not supported. "
            "Both of them read the same pdbqt that Vina writes, and where the "
            "flexible-residue blocks end up relative to the second ligand was "
            "NOT measured: splitting it by guesswork would mix a side chain "
            "with a ligand.\n"
            "  Options: use one or the other in this run.")
    from . import flexres as _flexres
    flex_spec = (_flexres.normalise_spec(_flexres.wanted(a))
                 if flex_pair is not None else None)
    LOG.info("dock: parameters -> %s", dockparams.describe(dp))
    LOG.info("dock: preset '%s' = %s", dp.preset,
             dockparams.PRESET_NOTES.get(dp.preset, ""))
    seeds = dockparams.run_seeds(dp)

    # F960: the poses a GROUPED invocation left are an answer to THIS run only
    # if this run asked for the grouped pass, and --force re-docks. The flag
    # only reached `pipeline.should_skip`, so with --gpu-screen it was handing
    # back the old file instead of running the binary again.
    from . import gpuscreen
    reuse_batch = gpuscreen.wanted(a) and not getattr(a, "force", False)
    if gpuscreen.wanted(a) and getattr(a, "force", False):
        LOG.info("dock: --force -> the poses of the grouped invocation "
                 "(--gpu-screen) are NOT reused; the binary runs again "
                 "(F960).")

    if len(cands) > 1:
        LOG.info("dock: %d candidate boxes -> all of them are docked and "
                 "compared", len(cands))

    results: list[dict] = []
    failures: list[str] = []
    for cand in cands:
        rank = int(cand.get("rank", 1))
        center = list(cand["center"])
        # box priority: --box (console) > box suggested by fpocket > default
        box = box_cli or cand.get("box") or _default_box(p.lig_pdbqt, rank)
        out_pdbqt = p.dock_out_rank(rank) if len(cands) > 1 else p.dock_out
        _check_ligand_fits(p.lig_pdbqt, box, rank)
        if dockengines.engine(dp.engine).gpu:
            # the binary has a box cap depending on how it was compiled: it has
            # to abort BEFORE taking the GPU, not halfway (dockengines.py)
            dockengines.check_gpu_params(dp, box, dp.gpu_box_limit)
        LOG.info("dock: box #%d | centre=%s | box=%s | %d run(s)  (%s)",
                 rank, [round(c, 3) for c in center], box, dp.runs,
                 cand.get("source", ""))

        # --- independent runs in this box ---
        runs: list[dict] = []
        # F194: the STAGE does not retry a run that failed (that would be
        # another sample and would hide an unstable engine). The only retry
        # there is lives one level below, in dockengines.dock_one_gpu, and only
        # for the OpenCL error that kills the binary BEFORE it computes: with a
        # fixed seed that is the same run, not another one. Either way the n
        # that is reported has to be the one ACHIEVED and the failure has to be
        # WRITTEN down: with the LOG.warning alone, the record said 'runs: 3'
        # over n = 2.
        failed: list[dict] = []
        for i, sd in enumerate(seeds, 1):
            # each run writes its own pdbqt; the one of the best is promoted
            run_pdbqt = (out_pdbqt if dp.runs == 1
                         else p.dock_out_run(rank, i))
            if dp.runs > 1:
                LOG.info("dock: box #%d, run %d/%d (seed=%d)",
                         rank, i, dp.runs, sd)
            try:
                # `flex` is only passed when there IS a flexible receptor: the
                # rigid call stays exactly the signature it always had
                extra_kw = {} if flex_pair is None else {"flex": flex_pair}
                if reuse_batch:
                    # F960: opt-in, like the flag that produced the batch
                    extra_kw["reuse_batch"] = True
                if extras:
                    extra_kw["extra_ligands"] = [
                        str(p.extra_lig_pdbqt(rn)) for _s, rn in extras]
                affinities = _dock_one(str(p.receptor_pdbqt), str(p.lig_pdbqt),
                                       center, box, dp, sd, run_pdbqt,
                                       **extra_kw)
                if extras:
                    _split_multiligand_output(ctx, run_pdbqt, extras)
                if flex_pair is not None:
                    from . import flexres
                    n_flex = _split_flex_output(run_pdbqt,
                                                flexres.wanted(ctx.args))
                    LOG.info("dock: box #%d run %d -> side chains of %d pose(s)"
                             " in %s", rank, i, n_flex,
                             _flex_sidecar(run_pdbqt).name)
            except StageError as e:
                if len(cands) == 1 and dp.runs == 1:
                    raise
                LOG.warning("dock: box #%d run %d failed (%s)",
                            rank, i, str(e).splitlines()[0])
                failures.append(f"#{rank}/run{i}: {str(e).splitlines()[0]}")
                failed.append({"run": i, "seed": sd,
                               "error": str(e).splitlines()[0],
                               # F291: a run that went through every F194
                               # retry and still failed says so
                               "attempts": (dockengines.LAST_GPU_ATTEMPTS
                                            if dockengines.engine(
                                                dp.engine).gpu
                                            else 1)})
                continue
            run_rec = {
                "run": i, "seed": sd, "affinities": affinities,
                # F194: a retry that WORKED has to be written down too, or
                # the record says the engine behaved and it did not
                "attempts": (dockengines.LAST_GPU_ATTEMPTS
                             if dockengines.engine(dp.engine).gpu else 1),
                # F928: did these poses come from a GROUPED invocation of the
                # GPU binary (a batch of ligands in one process)? With a
                # random stream shared inside the batch (F929) that is part
                # of how the result was obtained, so it goes to the record.
                "batched": (dockengines.LAST_GPU_BATCHED
                            if dockengines.engine(dp.engine).gpu else False),
                "best_affinity": min(affinities),
                "poses_file": run_pdbqt.name,
            }
            run_rec.update(top_coords_record(
                run_pdbqt, extras, main=str(getattr(a, "resname", "") or "LIG")))
            runs.append(run_rec)
            LOG.info("dock: box #%d run %d -> %d poses | best = "
                     "%.2f kcal/mol", rank, i, len(affinities), min(affinities))

        if not runs:
            if len(cands) == 1:
                raise StageError(
                    "[dock] no run produced poses in the only box.\n  "
                    + "\n  ".join(failures))
            continue

        # the best-scoring run is the canonical one of this box
        best = min(runs, key=lambda r: r["best_affinity"])
        conv = dockparams.convergence(runs)
        retried = [r for r in runs if r.get("attempts", 1) > 1]
        if retried:
            LOG.warning(
                "dock: box #%d, %d run(s) needed more than one attempt of the "
                "binary (F194): %s. It is in the record (runs_attempts in "
                "dock_energies.json, run_records[].attempts in "
                "dock_candidates.json).",
                rank, len(retried),
                "; ".join(f"run {r['run']}: {r['attempts']} attempts"
                          for r in retried))
        if failed:
            # F194: the n of the convergence measurement is the one that was
            # left, not the one that was asked for. Let it show in the log AND
            # in the record.
            LOG.warning(
                "dock: box #%d convergence was measured over %d of %d run(s) "
                "asked for: %d failed (%s). The n that counts is the one "
                "achieved.", rank, len(runs), dp.runs, len(failed),
                "; ".join(f"run {c['run']}: {c['error']}" for c in failed))
        if dp.runs > 1:
            LOG.info("dock: box #%d convergence -> %s", rank, conv["verdict"])
            if conv["converged"] is False:
                LOG.warning("dock: box #%d the search did NOT converge.", rank)
            if best["poses_file"] != out_pdbqt.name:
                copy_file(p.work / best["poses_file"], out_pdbqt)
                if flex_pair is not None:
                    # the side chains travel with their poses: a sidecar of
                    # another run would be the conformation of another search
                    copy_file(_flex_sidecar(p.work / best["poses_file"]),
                              _flex_sidecar(out_pdbqt))
                for _s, rn in extras:
                    # the pose of every ligand of the set comes from the SAME
                    # run: mixing runs would mix searches
                    copy_file(_extra_sidecar(p.work / best["poses_file"], rn),
                              _extra_sidecar(out_pdbqt, rn))
                LOG.info("dock: box #%d -> run %d (seed %d, best score) is "
                         "used as the canonical poses in %s",
                         rank, best["run"], best["seed"], out_pdbqt.name)

        affinities = best["affinities"]
        results.append({"rank": rank, "center": center, "box": box,
                        "source": cand.get("source", ""),
                        "affinities": affinities,
                        "best_affinity": best["best_affinity"],
                        "poses_file": out_pdbqt.name,
                        "seed": best["seed"],
                        "convergence": conv,
                        # F291: NOT under "runs": as_dict() below also has a
                        # "runs" (the n asked for) and it overwrote this list,
                        # seeds and F194 attempts included
                        "run_records": [{k: v for k, v in r.items()
                                         if k != "top_coords"} for r in runs],
                        **{k: v for k, v in dp.as_dict().items()
                           if k != "seed"},
                        # F194: asked for vs achieved (the 'runs' key that
                        # as_dict() leaves is the one ASKED FOR)
                        "runs_ok": len(runs),
                        "runs_failed": len(failed),
                        "runs_failures": failed})

    if not results:
        raise StageError(
            "[dock] no candidate box produced poses.\n  "
            + "\n  ".join(failures)
            + "\n  Check the centre/box size (--center-xyz/--box) or run "
              "'molechestra pockets' to inspect the cavities.")

    winner = min(results, key=lambda r: r["best_affinity"])
    if len(results) > 1:
        LOG.info("dock: comparison of cavities:")
        for r in sorted(results, key=lambda r: r["best_affinity"]):
            mark = " <= chosen" if r["rank"] == winner["rank"] else ""
            LOG.info("  box #%d  best affinity %.2f kcal/mol  centre=%s%s",
                     r["rank"], r["best_affinity"],
                     [round(c, 2) for c in r["center"]], mark)
        # the winning box becomes the canonical one for the later stages
        copy_file(p.dock_out_rank(winner["rank"]), p.dock_out)
        if flex_pair is not None:
            copy_file(_flex_sidecar(p.dock_out_rank(winner["rank"])),
                      _flex_sidecar(p.dock_out))
        for _s, rn in extras:
            copy_file(_extra_sidecar(p.dock_out_rank(winner["rank"]), rn),
                      _extra_sidecar(p.dock_out, rn))
        LOG.info("dock: cavity #%d is used for the rest of the pipeline "
                 "(poses in %s).", winner["rank"], p.dock_out.name)

    p.dock_compare.write_text(json.dumps(
        {"candidates": results, "chosen_rank": winner["rank"]}, indent=2))
    # --flex-residues: the side chains of the CANONICAL poses are promoted to
    # flex_sidechains.json, which is what 'assemble' reads.
    for _s, rn in extras:
        # F240: with a single candidate box the sidecar of the canonical run
        # IS dock_out_<RESNAME>.pdbqt, and copying a file onto itself is an
        # error (SameFileError), not a no-op.
        src = _extra_sidecar(p.dock_out, rn)
        if src.resolve() != p.extra_dock_out(rn).resolve():
            copy_file(src, p.extra_dock_out(rn))
        LOG.info("dock: poses of the extra ligand %s -> %s", rn,
                 p.extra_dock_out(rn).name)
    if flex_pair is not None:
        copy_file(_flex_sidecar(p.dock_out), p.flex_sidechains)
        LOG.info("dock: side-chain conformations -> %s",
                 p.flex_sidechains.name)
    elif p.flex_sidechains.exists():
        # a rigid re-run must not leave behind the side chains of a flexible
        # one: 'assemble' would apply a conformation nobody asked for
        p.flex_sidechains.unlink()
        LOG.info("dock: the flex_sidechains.json of a previous flexible run "
                 "was removed (this run is rigid).")
    # F220: with the GPU engine there is no version to ask an API for: the
    # binary IS the engine, so its md5 goes to the RECORD as well (not only to
    # state.json), which is what gets read to report.
    engine_md5 = None
    if dockengines.engine(dp.engine).gpu and dp.gpu_bin:
        try:
            engine_md5 = dockengines.file_md5(Path(dp.gpu_bin))
        except OSError as e:                    # pragma: no cover - defensive
            LOG.debug("dock: could not hash the GPU binary: %s", e)
    # dock_energies.json is the METHODS record of this stage: it carries
    # everything that has to be reported (engine, version, box, sampling
    # settings, convergence).
    p.dock_energies.write_text(json.dumps(
        {"affinities": winner["affinities"], "center": winner["center"],
         "box": winner["box"], "chosen_rank": winner["rank"],
         "source": winner["source"],
         "engine": dockengines.engine_label(dp.engine, dp),
         "engine_md5": engine_md5,
         "params": dp.as_dict(),
         "preset_note": dockparams.PRESET_NOTES.get(dp.preset, ""),
         # --flex-residues: it has to be reported, because the receptor is not
         # the one of the rest of the project (meeko instead of obabel)
         "flex_residues": flex_spec,
         "flex_receptor_tool": (None if flex_pair is None
                                else "mk_prepare_receptor.py (meeko 0.7.1)"),
         "extra_ligands": [rn for _s, rn in extras] or None,
         "affinity_is_of_the_set": bool(extras),
         "convergence": winner.get("convergence"),
         # F194: `params.runs` are the runs ASKED FOR; these are the ones there
         # really were. A failed run is not retried, but it is not silently
         # dropped either: without this the record said 'runs: 3' over n = 2.
         "runs_ok": winner.get("runs_ok"),
         "runs_failed": winner.get("runs_failed"),
         "runs_failures": winner.get("runs_failures", []),
         # F194/F291: attempts of the binary per achieved run (1 = no retry)
         "runs_attempts": [r.get("attempts", 1)
                           for r in winner.get("run_records", [])],
         # F928: which runs came from a grouped invocation (--gpu-screen).
         # With the random stream shared inside a batch (F929) it has to be
         # reportable: it is not the same sample as the same ligand alone.
         "runs_batched": [bool(r.get("batched"))
                          for r in winner.get("run_records", [])],
         "seed_effective": winner.get("seed")}, indent=2))

    aff = winner["affinities"]
    LOG.info("dock: %d poses. Best affinity = %.2f kcal/mol; worst = %.2f",
             len(aff), min(aff), max(aff))
    for i, val in enumerate(aff[:dp.n_poses], 1):
        LOG.debug("  pose %2d: %.2f kcal/mol", i, val)
    if len(aff) < dp.n_poses:
        LOG.info("dock: %d poses were asked for and Vina returned %d: the rest "
                 "fall outside energy_range=%.1f kcal/mol. Raise it with "
                 "--energy-range if you want to see them.",
                 dp.n_poses, len(aff), dp.energy_range)

    # the effective centre is recorded (placepose/reports use it)
    ctx.state.set_meta(dock_center=winner["center"], dock_box=winner["box"],
                       dock_chosen_rank=winner["rank"],
                       dock_preset=dp.preset,
                       dock_engine=dp.engine,
                       dock_converged=(winner.get("convergence") or {})
                       .get("converged"))
    extra = {"best_affinity": min(aff), "n_poses": len(aff),
             "chosen_rank": winner["rank"],
             "n_candidates": len(results),
             "preset": dp.preset, "runs": dp.runs,
             # F194: 'runs' is what was asked for; these two, what was achieved
             "runs_ok": winner.get("runs_ok"),
             "runs_failed": winner.get("runs_failed"),
             "engine": dp.engine,
             # --flex-residues: which side chains were sampled, and with which
             # receptor preparation (it is NOT the obabel one)
             "flex_residues": flex_spec,
             "flex_receptor_tool": (None if flex_pair is None
                                    else "mk_prepare_receptor.py (meeko)"),
             # --extra-ligand: the affinity is of the SET, so which ligands
             # made it up has to be on the record
             "extra_ligands": [rn for _s, rn in extras] or None,
             # F212: the effective seed goes to the state, not only to
             # dock_energies.json: it is where 'molechestra methods' builds the text
             # from, and without it the docking cannot be repeated. 'seed' is
             # the base of the series (run_seeds derives it);
             # 'seed_effective', the one of the winning run.
             "seed": dp.seed,
             "seed_effective": winner.get("seed"),
             "converged": (winner.get("convergence") or {}).get("converged")}
    if not dockengines.engine(dp.engine).exhaustiveness:
        # F221: with the GPU engine 'exhaustiveness' does NOT apply (the option
        # is commented out in its main.cpp and num_tasks stays at 1), so the
        # number is not persisted: persisting it would assert that it had an
        # effect.
        extra["exhaustiveness_note"] = dockparams.EXHAUSTIVENESS_GPU_NOTE
    else:
        extra["exhaustiveness"] = dp.exhaustiveness
    if dockengines.engine(dp.engine).gpu and dp.gpu_bin:
        # the binary IS the engine: its hash is part of the identity of the run
        # (there is no version to ask it for, as there is with the python API).
        # It was computed above, so that it goes to the methods record as well.
        if engine_md5:
            extra["engine_md5"] = engine_md5
        extra["gpu_thread"] = dp.gpu_thread
        extra["gpu_search_depth"] = dp.gpu_search_depth
    ctx.state.record("dock",
                     inputs=[p.receptor_pdbqt, p.lig_pdbqt],
                     outputs=[p.dock_out, p.dock_energies],
                     extra=extra)


def _extra_ligands(ctx: Ctx, dp) -> list[tuple[str, str]]:
    """--extra-ligand: the other ligands of the set, checked (multilig.py).

    Empty = the usual single-ligand route and nothing changes.
    """
    from . import multilig
    extras = multilig.of_run(ctx)
    if not extras:
        return []
    p = ctx.paths
    from .context import ligand_copies
    n_copies = ligand_copies(ctx)
    if n_copies and int(n_copies) > 1:
        # it used to abort in 'assemble', after docking AND after the RESP of
        # every ligand: hours of GPU and QM for a combination that was never
        # going to be assembled
        raise PreflightError(
            f"--extra-ligand together with --n-lig-copies {n_copies} is not "
            "supported: the copies are built by carrying the pose of the main "
            "ligand to each equivalent site, and there is no measured way to "
            "say where the OTHER ligands of the set go in those sites.\n"
            "  Options: --n-lig-copies 1, or prepare one system per site.")
    if not dockengines.engine(dp.engine).multi_ligand:
        raise PreflightError(
            f"--extra-ligand is impossible with --dock-engine {dp.engine}: "
            "the AutoDock-Vina-GPU 2.1 binary takes ONE '--ligand' (or a "
            "directory of ligands it docks ONE BY ONE), not several at once "
            "in the same box.\n"
            "  Options: --dock-engine vina-cpu (the default; its python API "
            "does take a list), or drop --extra-ligand.")
    check_files([(p.extra_lig_pdbqt(rn),
                  f"lig_{rn}.pdbqt of the extra ligand {rn} (output of "
                  f"'ligprep')") for _sm, rn in extras])
    LOG.warning(
        "dock: --extra-ligand -> %d ligands in the SAME box (%s + %s). Vina "
        "returns ONE affinity per pose, which is that of the whole set: it "
        "does not decompose it per ligand and molechestra does not invent the "
        "decomposition.", len(extras) + 1,
        (ctx.args.resname or "LIG").upper(),
        ", ".join(rn for _s, rn in extras))
    return extras


def _split_multiligand_output(ctx: Ctx, out_pdbqt: Path,
                              extras: list[tuple[str, str]]) -> None:
    """One pdbqt per ligand. `out_pdbqt` is left with the MAIN ligand only, so
    placepose and meeko read exactly what they always read."""
    from . import multilig
    text = out_pdbqt.read_text(encoding="utf-8", errors="replace")
    n = multilig.count_ligands_per_model(text)
    if n != len(extras) + 1:
        raise StageError(
            f"[dock] {len(extras) + 1} ligands were docked and "
            f"{out_pdbqt.name} carries {n} per pose. molechestra does not guess "
            "which block is which ligand: re-run 'dock'.")
    parts = multilig.split_ligands(text, n)
    out_pdbqt.write_text(parts[0], encoding="utf-8")
    for (_smiles, resname), chunk in zip(extras, parts[1:]):
        _extra_sidecar(out_pdbqt, resname).write_text(chunk, encoding="utf-8")


def top_coords_record(run_pdbqt: Path, extras, main: str = "") -> dict:
    """What one run contributes to the convergence record: the heavy atoms of
    pose #1, kept SEPARATE per ligand.

    F451: `_split_multiligand_output` leaves `run_pdbqt` with the MAIN ligand
    only, so reading just that file compared one molecule out of the set. The
    pose of a co-docked set is the pose OF THE SET (PROJECT §5.35): two runs
    that agree on the main ligand and put the other one 8 A away are not the
    same solution.

    F452: but they must NOT be merged into one list either. One RMSD over the
    pooled atoms is an AVERAGE, and the verdict compares it against a single
    threshold (`POSE_SAME_RMSD`): a molecule that really moved is then hidden
    behind one that did not, and with 17 + 22 atoms the main ligand needed
    2.0*sqrt(39/17) = 3.03 A to trip the same 2.0 A. That is the same silent
    "it says CONVERGE and it did not" that F451 was about. So each ligand
    keeps its own list and `convergence` takes the WORST of them.

    `top_coords` (the flat list of the main ligand) stays in the record so
    that a single-ligand run is byte for byte what it always was.
    """
    main_coords = dockparams.heavy_coords_first_pose(
        run_pdbqt.read_text(encoding="utf-8", errors="replace"))
    rec: dict = {"top_coords": main_coords}
    if not extras:
        return rec
    groups = [[str(main or "ligand").upper(), main_coords]]
    for _smiles, resname in extras:
        side = _extra_sidecar(run_pdbqt, resname)
        if not side.exists():                 # pragma: no cover - defensive
            raise StageError(
                f"[dock] {side.name} is missing: the poses of {resname} were "
                "not split off and the convergence of the set cannot be "
                "measured. Re-run 'dock'.")
        groups.append([str(resname).upper(), dockparams.heavy_coords_first_pose(
            side.read_text(encoding="utf-8", errors="replace"))])
    rec["top_coords_per_ligand"] = groups
    return rec


def _extra_sidecar(out_pdbqt: Path, resname: str) -> Path:
    """Poses of one extra ligand for THAT run (the ones of the canonical run
    are promoted to dock_out_<RESNAME>.pdbqt at the end)."""
    return out_pdbqt.with_name(f"{out_pdbqt.stem}_{resname.upper()}.pdbqt")


def _flex_pair(ctx: Ctx, dp) -> tuple[str, str] | None:
    """The (rigid, flexible) receptor pair when --flex-residues was asked for.

    None = the usual route: the single rigid receptor.pdbqt of obabel, which
    is the one all the validation of the project is measured with.
    """
    from . import flexres
    p = ctx.paths
    residues = flexres.wanted(ctx.args)
    if not residues:
        return None
    if not dockengines.engine(dp.engine).flex_residues:
        raise PreflightError(
            f"--flex-residues is impossible with --dock-engine {dp.engine}: "
            "the AutoDock-Vina-GPU 2.1 binary has no option for flexible "
            "residues (there is no '--flex' in its main.cpp; it only takes "
            "'--receptor').\n"
            "  Options: --dock-engine vina-cpu (the default, which is the one "
            "with the python API that accepts the pair), or drop "
            "--flex-residues.")
    if not p.receptor_mk_rigid.is_file() or not p.receptor_mk_flex.is_file():
        raise PreflightError(
            f"[dock] --flex-residues "
            f"{flexres.normalise_spec(residues)} but "
            f"{p.receptor_mk_rigid.name} / {p.receptor_mk_flex.name} are not "
            "there: it is 'recprep' that builds them.\n"
            "  Run 'molechestra recprep' with the SAME --flex-residues and then "
            "'dock' again.")
    # the file on disk has to carry the residues asked for TODAY: inheriting
    # the flag from state.json and a _flex of another run would dock something
    # else (the console always wins, but over the right file)
    flexres.check_flex_residues(p.receptor_mk_flex, residues)
    LOG.warning(
        "dock: --flex-residues %s -> the receptor is the meeko pair (%s + "
        "%s), NOT the obabel receptor the project's validation is measured "
        "with. The affinities are not comparable with the rigid runs.",
        flexres.normalise_spec(residues), p.receptor_mk_rigid.name,
        p.receptor_mk_flex.name)
    return str(p.receptor_mk_rigid), str(p.receptor_mk_flex)


def _flex_sidecar(out_pdbqt: Path) -> Path:
    """Where the side-chain conformations of THAT run are left (one per run;
    the one of the winner is promoted to flex_sidechains.json)."""
    return out_pdbqt.with_name(out_pdbqt.stem + "_flex.json")


def _split_flex_output(out_pdbqt: Path, residues) -> int:
    """Takes the flexible residues out of the pdbqt Vina wrote.

    `dock_out.pdbqt` is left carrying ONLY the ligand models, which is exactly
    what placepose/meeko already know how to read, and the side chains go to
    the sidecar. Returns how many poses carry side chains.
    """
    from . import flexres
    text = out_pdbqt.read_text(encoding="utf-8", errors="replace")
    lig_text, poses = flexres.split_poses(text)
    if not poses:
        raise StageError(
            f"[dock] --flex-residues "
            f"{flexres.normalise_spec(residues)} was asked for, but "
            f"{out_pdbqt.name} has no '{flexres.BEGIN_RES}' block: Vina "
            "returned no conformation for the side chains.\n"
            "  The docking would be rigid without saying so. Check that "
            "'recprep' really left the _flex receptor and that the engine is "
            "vina-cpu.")
    out_pdbqt.write_text(lig_text, encoding="utf-8")
    flexres.write_sidechains(_flex_sidecar(out_pdbqt), poses,
                             residues=residues,
                             poses_file=out_pdbqt.name)
    return len(poses)


def _vina_version() -> str:
    try:
        import vina
        return getattr(vina, "__version__", "?")
    except ImportError:                         # pragma: no cover - defensive
        return "?"


# minimum margin (A) between the extended ligand and the edge of the box: Vina
# needs room to TRANSLATE and ROTATE the molecule, not only to fit it in.
BOX_MARGIN = 4.0


@contextlib.contextmanager
def _vina_output_to_log():
    """F13: send what Vina writes on stdout to the logger.

    Vina is used through its python API, but the affinity table and the
    progress bar are printed by its C++ part straight to stdout: they did not
    end up in the log of the run (the README said they did). Descriptor 1 is
    redirected to a temporary file and afterwards dumped line by line to the
    logger."""
    import io
    import os
    import tempfile

    try:
        fd_out = sys.stdout.fileno()
    except (AttributeError, io.UnsupportedOperation):
        yield                      # stdout captured (pytest): nothing to touch
        return

    saved = os.dup(fd_out)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        try:
            sys.stdout.flush()
            os.dup2(tmp.fileno(), fd_out)
            yield
        finally:
            sys.stdout.flush()
            os.dup2(saved, fd_out)
            os.close(saved)
            tmp.seek(0)
            text = tmp.read().decode("utf-8", errors="replace")
            for line in text.splitlines():
                if line.strip():
                    LOG.info("  [vina] %s", line.rstrip())

def _ligand_extent(pdbqt: Path) -> float | None:
    """Largest distance between two atoms of the ligand (A). None if it cannot
    be computed."""
    import math

    xyz = []
    for line in pdbqt.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            try:
                xyz.append((float(line[30:38]), float(line[38:46]),
                            float(line[46:54])))
            except ValueError:
                continue
    if len(xyz) < 2:
        return None
    worst = 0.0
    for i in range(len(xyz)):
        xi, yi, zi = xyz[i]
        for j in range(i + 1, len(xyz)):
            xj, yj, zj = xyz[j]
            d = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2)
            worst = max(worst, d)
    return worst


def _default_box(lig_pdbqt: Path, rank: int) -> list[float]:
    """The box when nobody fixed it (neither --box nor fpocket): 20 A, or more
    if the ligand does not fit with room to turn.

    It used to be a fixed 20 A and a long ligand aborted in dock asking for
    --box (campaign 2026-10-06: imatinib in 1IEP measures 21.7 A). A box the
    user ASKED FOR is not touched: there _check_ligand_fits is still in
    charge."""
    extent = _ligand_extent(Path(lig_pdbqt))
    side = DEFAULT_BOX[0]
    if extent is not None and extent + BOX_MARGIN > side:
        side = float(math.ceil(extent + 2 * BOX_MARGIN))
        LOG.info("dock: box #%d enlarged from %.0f to %.0f A per side: the "
                 "ligand measures %.1f A end to end (--box fixes it by hand)",
                 rank, DEFAULT_BOX[0], side, extent)
    return [side, side, side]


def _check_ligand_fits(lig_pdbqt: Path, box, rank: int) -> None:
    """F9: that the ligand FITS in the box, and with room to turn.

    Vina does not warn if the box is small: it simply returns bad poses or
    none. The criterion is the size of the extended ligand (largest distance
    between two of its atoms) against the shortest edge of the box."""
    extent = _ligand_extent(Path(lig_pdbqt))
    if extent is None:
        return
    shortest = min(float(b) for b in box)
    if shortest < extent:
        raise PreflightError(
            f"[dock] the ligand does not fit in box #{rank}: it measures "
            f"{extent:.1f} A end to end and the shortest edge is "
            f"{shortest:.1f} A.\n"
            f"  Enlarge the box:  --box {extent + 2 * BOX_MARGIN:.0f},"
            f"{extent + 2 * BOX_MARGIN:.0f},{extent + 2 * BOX_MARGIN:.0f}\n"
            f"  (or raise --pocket-pad if the box was proposed by fpocket).")
    if shortest < extent + BOX_MARGIN:
        LOG.warning("dock: box #%d is tight: the ligand measures %.1f A and "
                    "the shortest edge is %.1f A (less than %.0f A of margin). "
                    "Vina can hardly rotate it; consider --box %.0f,%.0f,%.0f",
                    rank, extent, shortest, BOX_MARGIN,
                    extent + 2 * BOX_MARGIN, extent + 2 * BOX_MARGIN,
                    extent + 2 * BOX_MARGIN)
    else:
        LOG.debug("dock: box #%d ok (ligand %.1f A, shortest edge %.1f A)",
                  rank, extent, shortest)

def _dock_one(receptor: str, ligand: str, center, box,
              dp: dockparams.DockParams, seed: int,
              out_pdbqt: Path,
              flex: tuple[str, str] | None = None,
              extra_ligands: list[str] | None = None,
              reuse_batch: bool = False) -> list[float]:
    """One complete docking in one box, with one seed.

    It dispatches to the chosen engine (`--dock-engine`, see dockengines.py):
      * 'vina-cpu' (default): the python API of Vina 1.2.x, right below;
      * 'vina-gpu': the AutoDock-Vina-GPU 2.1 binary.
    Both return the same thing (the list of affinities) and leave the same
    multi-model pdbqt, so the rest of the stage does not change.

    CAREFUL with energy_range: `energies()` and `write_poses()` carry it at 3.0
    BY DEFAULT, so it has to be passed explicitly or Vina trims the poses
    silently (see dockparams.py)."""
    if not dockengines.engine(getattr(dp, "engine", None)).flex_residues:
        if flex is not None:                  # pragma: no cover - defensive
            raise PreflightError(
                "--flex-residues is impossible with --dock-engine vina-gpu "
                "(the binary has no option for flexible residues).")
        if extra_ligands:                     # pragma: no cover - defensive
            raise PreflightError(
                "--extra-ligand is impossible with --dock-engine vina-gpu "
                "(the binary docks one ligand at a time).")
        return dockengines.dock_one_gpu(receptor, ligand, center, box, dp,
                                        seed, Path(out_pdbqt),
                                        work=Path(out_pdbqt).parent,
                                        reuse_batch=reuse_batch)
    try:
        from vina import Vina
    except ImportError as e:
        raise PreflightError(
            "the python module 'vina' is not available.\n"
            "  conda install -n molechestra -c conda-forge vina   (or: molechestra install)"
        ) from e

    cpu = int(getattr(dp, "cpu", 0) or 0)
    if cpu:
        # F450: opt-in. With cpu=0 (the default) the call and the log are the
        # historical ones, byte for byte.
        LOG.info("dock: --dock-cpu %d -> Vina is limited to %d CPU thread(s). "
                 "It does not change the result (F237), only how much of the "
                 "machine is taken.", cpu, cpu)
    try:
        with _vina_output_to_log():
            v = Vina(sf_name=dp.sf, seed=seed, cpu=cpu, verbosity=1)
            if flex is not None:
                # --flex-residues: the PAIR meeko wrote. Vina 1.2.7:
                # set_receptor(rigid_pdbqt_filename, flex_pdbqt_filename).
                # The rigid part is the meeko one and NOT receptor.pdbqt: they
                # are two preparations of the same thing and mixing them would
                # count the side-chain atoms twice.
                v.set_receptor(flex[0], flex[1])
            else:
                v.set_receptor(receptor)
            if extra_ligands:
                # Vina 1.2.7 takes a LIST and docks them all in the same box:
                # it is one search over the whole set, not one per ligand
                v.set_ligand_from_file([ligand, *extra_ligands])
            else:
                v.set_ligand_from_file(ligand)
            v.compute_vina_maps(center=[float(c) for c in center],
                                box_size=[float(b) for b in box],
                                spacing=dp.spacing)
            LOG.info("dock: maps computed; starting the search (it may take a "
                     "while)...")
            v.dock(exhaustiveness=dp.exhaustiveness, n_poses=dp.n_poses,
                   min_rmsd=dp.min_rmsd, max_evals=dp.max_evals)
            v.write_poses(str(out_pdbqt), n_poses=dp.n_poses,
                          energy_range=dp.energy_range, overwrite=True)
            energies = v.energies(n_poses=dp.n_poses,
                                  energy_range=dp.energy_range)
    except Exception as e:
        raise StageError(
            f"[dock] Vina failed with centre={[round(float(c), 3) for c in center]} "
            f"box={box}: {e}\n"
            "  Typical causes: the box falls outside the maps or is too small "
            "for the ligand;\n"
            "  receptor.pdbqt has no atoms in that region; "
            "the pdbqt of the ligand is wrong.\n"
            "  Inspect the cavities with 'molechestra pockets' or fix the box with "
            "--center-xyz/--box.") from e

    affinities = [float(row[0]) for row in energies]
    if not affinities:
        raise StageError("[dock] Vina produced no poses in this box.")
    if not out_pdbqt.exists() or out_pdbqt.stat().st_size == 0:
        raise StageError(f"[dock] Vina did not write {out_pdbqt.name}.")
    return affinities
