"""'analyze' subcommand - analysis of the trajectories that have ALREADY run.

It is NOT part of the 'all' preparation chain: it runs after the MD have
finished, on a system prepared by molechestra (or on any prmtop + trajectories,
passing the paths by hand).

Available analyses (each one can be asked for on its own, or all at once):

  rmsd      RMSD of the RECEPTOR (backbone, with fitting), of the LIGAND and of
            the COFACTOR (without fitting, in the frame of the protein: what
            measures whether they move INSIDE the site and not how the whole
            system rotates) and of the COMPLEX (all the solute, heavy atoms).
            Plus the radius of gyration.
  rmsf      per-residue fluctuation (CA) with respect to the average structure.
  pca       cartesian principal component analysis on the CA: covariance
            matrix, eigenvalues (% of variance explained) and projection of the
            trajectory onto the first modes.
  cluster   clustering of the LIGAND without fitting = binding modes, with a
            representative PDB of each cluster. Optionally the backbone too.
  dist      REACTIVE DISTANCE: the atom pair that defines the reaction
            coordinate (e.g. NADPH@C4N ... LIG@C1, or FAD@N5 ... LIG@C7), with
            the percentage of time below a threshold.
  hbonds    hydrogen bonds ligand<->protein and cofactor<->protein.
  contacts  residues in contact with the ligand (< 4.5 A, heavy atoms).
  natcontacts  native contacts (Q) within a group of residues or between two of
               them (--nc-groups); outside 'all'.

  all       all of them (default).

HOW IT IS USED

    # everything, on a system prepared by molechestra
    molechestra analyze -o systems/3ZDN_RR

    # only some things
    molechestra analyze -o systems/3ZDN_RR --analyses rmsd,dist

    # one by one (it is the same thing, they can be chained)
    molechestra analyze -o systems/3ZDN_RR --analyses rmsf

The expensive stages (stripping the solvent) are done ONCE and stay cached in
<output>/analysis/: asking for another analysis afterwards does not read the
full .nc again. With --force everything is redone.

HOW IT IS BUILT

All the heavy work is done by cpptraj, just like in the manual analysis of
5G6R: each step is an inspectable and re-runnable .in file in
<output>/analysis/cpptraj/, the raw data stay in analysis/data/*.dat, and a
final Python step sums them up into analysis/summary.json +
analysis/SUMMARY.md. The idea is that nothing stays hidden inside the program:
the .in file is the documentation of the analysis.

The masks (:1-577 the protein, :580 the ligand...) are NOT written by hand:
they are deduced from the prmtop by reading the residue names, so it works the
same in a monomer, in a dimer or with several copies of the cofactor.

HOW IT IS SPLIT (2026-09-28)

This file is only the entry point: `analyze()` calls the pieces in order. Each
piece lives in molechestra/analysis/, and each module uses only those ABOVE it in
this list (never the other way round):

  legacy_keys  old (Spanish) -> current keys of summary.json (F281)
  constants    which analyses there are, what is solvent, thresholds
  topology     read the prmtop; cpptraj masks; parse pairs/triplets
  clustering   which clustering cpptraj runs and with what (the option table)
  masks        which atoms each measurement uses (the mask table, F993)
  solvent      what is done with the water: thrown away, kept, or the N
               closest ones (F990)
  imaging      the autoimage anchor (F992)
  config       AnaCfg: the configuration of the run (flags + state.json)
  fingerprint  what each cache was computed from (<cache>.source.json, F294)
  cpptraj      run cpptraj, strip the solvent, locate the site
  calculations rmsd, rmsf, pca, cluster, dist, hbonds, contacts, natcontacts
  energy       MM-GBSA
  summary      from the .dat files to numbers (statistics, NAC, convergence)
  report       SUMMARY.md, HTML report and console summary

All the names are re-exported from here, so `from molechestra.s12_analyze import X`
still works the same as before it was split.
"""

from __future__ import annotations

import logging

from . import report
from . import sitecheck
from .analysis.calculations import (
    _ana_cluster,
    _ana_contacts,
    _ana_dist,
    _ana_hbonds,
    _ana_natcontacts,
    _ana_pca,
    _ana_rmsd,
    _ana_rmsf,
    _reactive_pairs,
)
from .analysis.config import (
    RE_CHUNK,
    AnaCfg,
    _group,
    _apply_reaction,
    _build_cfg,
    _find_trajs,
    _natural,
    _ligand_names,
    _pick_cpptraj,
    _pick_reference,
    _stage_arg,
)
from .analysis.constants import (
    AMINO_ACIDS,
    ANALYSES,
    DEFAULT_NAC_ANGLE,
    EXTRA,
    IONS,
    NAC_CUTOFF,
    PCA_VECS,
    SITE_MIN_RES,
    SITE_RADIUS,
    SOLVENT,
)
from .analysis.cpptraj import (
    _check_cpptraj_log,
    _cpptraj,
    _detect_ntwprt,
    _header,
    _prep_stripped,
    _q,
    _ref_tag,
    _rel,
    _resolve_site,
    _strip_trajs,
    _trajin_all,
    netcdf_atoms,
)
from .analysis.energy import (
    MMGBSA_LEFTOVERS,
    _ana_mmgbsa,
    _clean_mmgbsa,
    _summarise_mmgbsa,
)
from .analysis.report import (
    _report_html,
    _kcal,
    _log_convergence,
    _log_mmgbsa,
    _log_summary,
    _markdown,
    _summarize,
    _convergence_table,
    _mmgbsa_table,
    _nac_table,
    _site_table,
)
from .analysis.summary import (
    BLOCK_SERIES,
    _blocks_of_one_replica,
    _convergence,
    _cosine_content,
    _write_block_curve,
    _frames_per_replica,
    _read_dat,
    _observables_across_replicas,
    _summarise_clusters,
    _summarise_nac,
    _summarise_pca,
    _series,
    _stats,
    _top_contacts,
    _top_hbonds,
    read_eigenvalues,
    nac_fractions,
    nac_indicator,
    total_variance,
)
from .analysis.topology import (
    TopoMap,
    _chains_from_runs,
    _expand,
    _mask,
    _res_name,
    _sanitise,
    map_topology,
    parse_angle_range,
    parse_atom_tuples,
    parse_mask_residues,
    parse_reactive_pairs,
    parse_residue_list,
    read_prmtop_residues,
)
from .context import Ctx

# EVERYTHING is re-exported: the code and the tests that do
# `from molechestra.s12_analyze import X` keep working the same as before the module
# was split.
__all__ = [
    "AMINO_ACIDS",
    "ANALYSES",
    "MMGBSA_LEFTOVERS",
    "DEFAULT_NAC_ANGLE",
    "EXTRA",
    "IONS",
    "NAC_CUTOFF",
    "PCA_VECS",
    "RE_CHUNK",
    "BLOCK_SERIES",
    "SITE_MIN_RES",
    "SITE_RADIUS",
    "SOLVENT",
    "AnaCfg",
    "TopoMap",
    "_group",
    "_ana_cluster",
    "_ana_contacts",
    "_ana_dist",
    "_ana_hbonds",
    "_ana_mmgbsa",
    "_ana_natcontacts",
    "_ana_pca",
    "_ana_rmsd",
    "_ana_rmsf",
    "_apply_reaction",
    "_blocks_of_one_replica",
    "_build_cfg",
    "_chains_from_runs",
    "_check_cpptraj_log",
    "_convergence",
    "_cosine_content",
    "_cpptraj",
    "_detect_ntwprt",
    "_write_block_curve",
    "_expand",
    "_find_trajs",
    "_frames_per_replica",
    "_header",
    "_report_html",
    "_kcal",
    "_read_dat",
    "_clean_mmgbsa",
    "_log_convergence",
    "_log_mmgbsa",
    "_log_summary",
    "_markdown",
    "_mask",
    "_natural",
    "_res_name",
    "_ligand_names",
    "_observables_across_replicas",
    "_pick_cpptraj",
    "_pick_reference",
    "_prep_stripped",
    "_q",
    "_reactive_pairs",
    "_ref_tag",
    "_rel",
    "_resolve_site",
    "_summarise_clusters",
    "_summarise_mmgbsa",
    "_summarise_nac",
    "_summarise_pca",
    "_sanitise",
    "_series",
    "_stage_arg",
    "_stats",
    "_strip_trajs",
    "_summarize",
    "_convergence_table",
    "_mmgbsa_table",
    "_nac_table",
    "_site_table",
    "_top_contacts",
    "_top_hbonds",
    "_trajin_all",
    "analyze",
    "read_eigenvalues",
    "map_topology",
    "nac_fractions",
    "nac_indicator",
    "netcdf_atoms",
    "parse_angle_range",
    "parse_atom_tuples",
    "parse_mask_residues",
    "parse_reactive_pairs",
    "parse_residue_list",
    "read_prmtop_residues",
    "report",
    "sitecheck",
    "total_variance",
]

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def analyze(ctx: Ctx) -> None:
    cfg = _build_cfg(ctx)

    LOG.info("analyze: system %s", cfg.prmtop.name)
    LOG.info("analyze: topology -> %s", cfg.topo.describe())
    LOG.info("analyze: %d replica(s): %s", cfg.n_reps,
             "; ".join("+".join(t.name for t in parts)
                       for parts in cfg.trajs))
    if any(len(parts) > 1 for parts in cfg.trajs):
        LOG.info("analyze: there are replicas split into chunks (--chunk-ns); "
                 "the pieces of each one are loaded together and in order.")
    LOG.info("analyze: analyses asked for -> %s", ", ".join(cfg.analyses))
    LOG.info("analyze: output in %s", cfg.outdir)

    cfg.outdir.mkdir(parents=True, exist_ok=True)
    cfg.data.mkdir(parents=True, exist_ok=True)
    cfg.scripts.mkdir(parents=True, exist_ok=True)

    # --- F461: was the ligand still in the site when production started? ---
    # It runs for EVERY system, with or without --unrestrained-ligand, and
    # BEFORE the analyses, because the answer decides what every number below
    # is about. It marks, it never stops (project decision, 2026-11-28):
    # anything that goes wrong comes back as 'not checked' WITH its reason.
    cfg.site_check = sitecheck.check_system(ctx, cfg=cfg)
    # --- F567: did the area of the bilayer reach a plateau? Marks, never
    # stops (a WARNING and the block at the top of SUMMARY.md) ---
    from .analysis import bilayer as bilayer_check
    cfg.bilayer = bilayer_check.check_work(cfg.work, prmtop=cfg.prmtop,
                                           trajs=cfg.trajs,
                                           data_dir=cfg.data)

    # --- step 0: topology and reference without solvent (done only once) ---
    _prep_stripped(cfg)

    # --- step 1: trajectories without solvent (same) ---
    _strip_trajs(cfg)

    # --- step 2: the binding site, for the local RMSD of the ligand (C#16) ---
    _resolve_site(cfg)

    # --- analyses ---
    done = []
    for name in ANALYSES + EXTRA:
        if name not in cfg.analyses:
            continue
        LOG.info("======== analysis: %s ========", name)
        {"rmsd": _ana_rmsd, "rmsf": _ana_rmsf, "pca": _ana_pca,
         "cluster": _ana_cluster, "dist": _ana_dist, "hbonds": _ana_hbonds,
         "contacts": _ana_contacts, "mmgbsa": _ana_mmgbsa,
         "natcontacts": _ana_natcontacts}[name](cfg)
        done.append(name)

    # --- summary ---
    summary = _summarize(cfg, done)
    LOG.info("analyze: done. %d analyses. Summary in %s",
             len(done), cfg.outdir / "SUMMARY.md")
    ctx.state.record("analyze",
                     inputs=[cfg.prmtop] + [t for g in cfg.trajs
                                            for t in g],
                     outputs=[cfg.outdir / "summary.json",
                              cfg.outdir / "SUMMARY.md"]
                     + ([] if cfg.no_html else [cfg.outdir / "report.html"]),
                     extra={"analyses": done, "n_replicas": cfg.n_reps,
                            "stride": cfg.stride,
                            "frames_per_replica": summary.get(
                                "frames_per_replica")})
