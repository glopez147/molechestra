"""analysis/report.py

From the numbers to what a person reads: summary.json, SUMMARY.md, the HTML
report and the console summary.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from .. import convergence as cv
from .. import report
from . import clustering, imaging, masks, solvent
from .energy import _summarise_mmgbsa, mmgbsa_runs
from .summary import (
    _cluster_noise,
    _convergence,
    _frames_per_replica,
    _read_dat,
    _summarise_clusters,
    _summarise_nac,
    _summarise_natcontacts,
    _summarise_pca,
    _series,
    _stats,
    _top_contacts,
    _top_hbonds,
)
from .topology import _mask, _res_name

if TYPE_CHECKING:  # only for the type annotations
    from .config import AnaCfg

LOG = logging.getLogger("molechestra")


def _summarize(cfg: AnaCfg, done: list[str]) -> dict:
    """Reads the .dat files and writes summary.json + SUMMARY.md."""
    res: dict = {
        "system": cfg.prmtop.stem,
        "prmtop": str(cfg.prmtop),
        "n_replicas": cfg.n_reps,
        "trajectories": [[str(t) for t in g] for g in cfg.trajs],
        "stride": cfg.stride,
        # what was measured of the production (the heating and the
        # equilibration are not in md*.nc): declaring it is part of reporting
        # the sampling
        "start_frame": cfg.start,
        "stop_frame": cfg.stop,
        "reference": str(cfg.ref) if cfg.ref else "first frame",
        # F990-F995: what every one of these numbers was measured ON. The
        # same reason as `cluster_settings`: a trajectory with its water, one
        # imaged around another anchor or one fitted on another mask is
        # another measurement, and read side by side they look identical.
        "preparation": {
            **solvent.settings(cfg.water, cfg.topo),
            **imaging.settings(cfg.image),
            **masks.settings(cfg.masks),
            "rmsd_reference": cfg.rmsd_ref,
            **({"extra_reference": str(cfg.extra_ref)}
               if cfg.extra_ref else {}),
        },
        "analyses": done,
        # F461: was the ligand still in the site when production started? It
        # goes into summary.json as well, not only into the prose: a verdict a
        # script cannot read is one nobody will cross-check.
        "site_check": getattr(cfg, "site_check", None),
        # F567
        "bilayer_area": getattr(cfg, "bilayer", None),
        # F167: system without a ligand and what was therefore not computed
        "no_ligand": bool(getattr(cfg, "no_ligand", False)),
        "omitted_no_ligand": dict(getattr(cfg, "skipped", None) or {}),
        "topology": {
            "protein_mask": cfg.topo.mask_protein,
            "n_protein_res": len(cfg.topo.protein),
            "n_chains": len(cfg.topo.chains),
            "ligand_mask": cfg.topo.mask_ligand,
            "ligand_resname": cfg.topo.lig_resname,
            "cofactor_mask": cfg.topo.mask_cofactor,
            "cofactor_resname": cfg.topo.cof_resname,
            # --extra-ligand: the other ligands of the set, which the site is
            # also detected around
            "extra_ligand_masks": {rn: _mask(v) for rn, v
                                   in sorted(cfg.topo.extra_ligands.items())},
            # F420/F421: WHICH molecule each single-ligand number is about,
            # and which ligand of the set was left out of what is measured
            # (it is still in the system). A number whose analyte the reader
            # cannot know is not a result.
            "analytes": list(cfg.analytes),
            "excluded_ligands": list(cfg.excluded_ligands),
            "site_radius": cfg.site_radius,
            "site_residues": list(cfg.site_residues),
            "site_residue_names": [_res_name(cfg, r)
                                   for r in cfg.site_residues],
        },
        "replicas": {},
    }

    for i in range(1, cfg.n_reps + 1):
        d = cfg.data / f"rep{i}"
        rep: dict = {}
        if "rmsd" in done:
            rep["rmsd_bb"] = {k: _stats(v) for k, v in
                              _series(Path(f"{d}_rmsd_bb.dat")).items()}
            rep["rmsd_lig"] = {k: _stats(v) for k, v in
                               _series(Path(f"{d}_rmsd_lig.dat")).items()}
            rep["rmsd_complex"] = {k: _stats(v) for k, v in
                                    _series(Path(f"{d}_rmsd_complex.dat")).items()}
            site = {k: _stats(v) for k, v in
                    _series(Path(f"{d}_rmsd_site.dat")).items()}
            if site:
                rep["rmsd_site"] = site
            rep["radgyr"] = {k: _stats(v) for k, v in
                             _series(Path(f"{d}_radgyr.dat")).items()}
        if "rmsf" in done:
            _cols, rows = _read_dat(Path(f"{d}_rmsf.dat"))
            vals = [f[1] for f in rows if len(f) > 1]
            rep["rmsf"] = _stats(vals)
            if rows:
                worst = sorted(((f[1], int(f[0])) for f in rows
                                if len(f) > 1), reverse=True)[:10]
                rep["rmsf_most_mobile"] = [
                    {"residue": r, "rmsf": round(v, 3)} for v, r in worst]
        if "dist" in done:
            rep["dist"] = {}
            for k, v in _series(Path(f"{d}_dist.dat")).items():
                st = _stats(v)
                if st:
                    below = sum(1 for x in v if x < cfg.nac_cutoff)
                    st["pct_below_cutoff"] = round(100.0 * below / len(v), 2)
                    st["cutoff"] = cfg.nac_cutoff
                rep["dist"][k] = st
            nac = _summarise_nac(cfg, Path(f"{d}_dist.dat"),
                               Path(f"{d}_angle.dat"), Path(f"{d}_face.dat"))
            if nac:
                rep["nac"] = nac
        if "contacts" in done:
            # one series per analyte (F422): the first one keeps the historic
            # key and the others go under their resname, so no table of the
            # set can be read as the main ligand's
            for n, rn in enumerate(cfg.analytes):
                tag = cfg.topo.series_tag(rn)
                cont = _top_contacts(cfg, Path(f"{d}_contacts_res{tag}.dat"))
                if n == 0:
                    rep["contacts"] = cont
                elif cont:
                    rep.setdefault("contacts_extra_lig", {})[rn] = cont
        if "natcontacts" in done:
            rep["natcont"] = _summarise_natcontacts(cfg, d)
        if "hbonds" in done:
            rep["hbonds"] = {}
            for n, rn in enumerate(cfg.analytes):
                tag = cfg.topo.series_tag(rn)
                block = {}
                for label, suffix in (("lig_donor", "hb_lig_don"),
                                      ("lig_acceptor", "hb_lig_acc")):
                    hb = _top_hbonds(Path(f"{d}_{suffix}{tag}.dat"))
                    if hb:
                        block[label] = hb
                if n == 0:
                    rep["hbonds"].update(block)
                elif block:
                    rep.setdefault("hbonds_extra_lig", {})[rn] = block
            for label, suffix in (("cof_donor", "hb_cof_don"),
                                  ("cof_acceptor", "hb_cof_acc")):
                hb = _top_hbonds(Path(f"{d}_{suffix}.dat"))
                if hb:
                    rep["hbonds"][label] = hb
        res["replicas"][f"rep{i}"] = rep

    # F358: the frames of EACH replica, not only those of rep1 (one replica may
    # have been cut short). Until F358 it was a single integer, the one of rep1:
    # _markdown still reads that form.
    frames = _frames_per_replica(cfg)
    if any(frames):
        res["frames_per_replica"] = {f"rep{i}": n
                                     for i, n in enumerate(frames, 1)}

    if "pca" in done:
        res["pca"] = _summarise_pca(cfg)
    if "cluster" in done:
        # --extra-ligand: each ligand of the set was clustered on its own, and
        # the table of the main one says nothing about the others
        res["clusters_lig"] = []
        # F947: dbscan and dpeaks leave frames OUT of every cluster (noise).
        # Without this the fractions of the table do not add up to 1 and
        # nothing says why.
        noise: dict = {}
        for rn in cfg.topo.ligand_resnames:
            tag = cfg.topo.series_tag(rn)
            cl = _summarise_clusters(
                cfg.data / f"clust_lig{tag}_summary.dat")
            n = _cluster_noise(cfg.data / f"clust_lig{tag}_info.dat")
            if not tag:
                res["clusters_lig"] = cl
                noise["clusters_lig"] = n
            elif cl:
                res.setdefault("clusters_extra_lig", {})[rn] = cl
                noise[rn] = n
        if cfg.cluster_bb:
            res["clusters_bb"] = _summarise_clusters(
                cfg.data / "clust_bb_summary.dat")
            noise["clusters_bb"] = _cluster_noise(
                cfg.data / "clust_bb_info.dat")
        res["clusters_noise"] = {k: v for k, v in noise.items()
                                 if v is not None}
        # F940: WHICH clustering produced those populations. Same reason as
        # the natcontacts block below: without the algorithm, the metric and
        # the parameters the table cannot be reproduced or cited.
        res["cluster_settings"] = clustering.settings(cfg.cluster)

    if "natcontacts" in done:
        # how 'native' was defined: without this Q cannot be reproduced or cited
        res["natcontacts"] = {
            "groups": [_mask(g) for g in cfg.nc_groups],
            "atoms": cfg.masks.contact_atoms or "every atom",
            "distance": cfg.nc_distance,
            "resoffset": (cfg.nc_resoffset if cfg.nc_resoffset is not None
                          else "cpptraj default"),
            "reference": (str(cfg.ref) if cfg.ref
                           else "first frame of each replica"),
            "ref_first_frame": cfg.ref is None,
            "cutoff": "hard (Q = native present / N native)",
        }
        if cfg.ref is None:
            res["natcontacts"]["warning"] = (
                "with --ref first each replica defines its own native "
                "contacts: the Q are not compared between replicas and do not "
                "enter the between-replica convergence.")

    if "mmgbsa" in done:
        # one dG per analyte (F422): they are different analytes, not the
        # pieces of one dG
        for n, run in enumerate(mmgbsa_runs(cfg)):
            mg = _summarise_mmgbsa(cfg, run)
            if not mg:
                continue
            if n == 0:
                res["mmgbsa"] = mg
            else:
                res.setdefault("mmgbsa_extra_lig", {})[run.resname] = mg

    conv = _convergence(cfg, res, done)
    if conv:
        res["convergence"] = conv

    if cfg.gamd:
        from .gamd_rw import reweight
        res["gamd"] = reweight(cfg)

    (cfg.outdir / "summary.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    md = _markdown(cfg, res)
    (cfg.outdir / "SUMMARY.md").write_text(md, encoding="utf-8", newline="\n")
    if not cfg.no_html:
        _report_html(cfg, res, md)
    _log_summary(cfg, res)
    return res


def _report_html(cfg: AnaCfg, res: dict, md: str) -> None:
    """The same summary, in an HTML with the figures inside (C#18).

    The content comes from the SUMMARY.md already built: a single source of
    truth. If something fails while drawing, the report is written anyway
    without that figure -a plot cannot bring down an analysis that has already
    been computed."""
    try:
        figs = report.figures(
            cfg.data, res, n_reps=cfg.n_reps, nac_cutoff=cfg.nac_cutoff,
            nac_angle=cfg.nac_angle, site_residues=cfg.site_residues)
        target = report.write_report(
            cfg.outdir / "report.html",
            f"MD analysis - {res['system']}", md, figs)
    except Exception as e:                       # pragma: no cover - defensive  # noqa: BLE001
        LOG.warning("analyze: could not write the HTML report (%s). The "
                    "SUMMARY.md and the summary.json are there all the same.",
                    e)
        return
    if figs:
        LOG.info("analyze: report with %d figure(s) in %s", len(figs), target)
    else:
        LOG.info("analyze: report in %s (no figures: matplotlib is missing)",
                 target)


def _nac_table(res: dict) -> list[str]:
    """Block of the report with the full NAC criterion and the prochiral
    face."""
    rows_nac, rows_face = [], []
    rng, criterion = None, None
    for rep, data in res["replicas"].items():
        for k, v in (data.get("nac") or {}).items():
            criterion = v.get("criterion", criterion)
            rng = v.get("angle_range", rng)
            rows_nac.append(
                f"| {rep} | {k} | {v.get('pct_dist_ok', '-')} | "
                f"{v.get('pct_angle_ok', '-')} | **{v.get('pct_nac', '-')}** | "
                f"{v.get('distance_only_overestimate', '-')} |")
            if "pct_nac_positive_face" in v:
                rows_face.append(
                    f"| {rep} | {k} | {v['pct_nac_positive_face']} | "
                    f"{v['pct_nac_negative_face']} | "
                    f"{v.get('face_ratio', '-')} | "
                    f"{v.get('face_excess_pct', '-')} |")
    if not rows_nac:
        return []

    L = ["### NAC criterion (near attack conformation)", ""]
    if rng:
        L += [(f"Distance below the threshold **and** angle between "
              f"**{rng[0]:.0f} and {rng[1]:.0f} degrees**. The original "
              "definition of NAC (Bruice) asks for both: with the distance "
              "alone, a frame in which the atoms are close but badly oriented "
              "is counted as productive."), ""]
    else:
        L += [(f"Criterion applied: **{criterion}**. Without `--nac-angle` this "
              "is the distance alone, which **overestimates** the reactive "
              "population."), ""]
    L += ["| replica | pair | % dist ok | % angle ok | % NAC | overestimate |",
          "|---|---|---|---|---|---|"] + rows_nac + [""]

    if rows_face:
        L += ["### Prochiral face attacked", "",
              ("The sign of the dihedral separates the two faces of the "
              "prochiral centre. molechestra does **not** assign them pro-R / pro-S: "
              "that depends on the CIP priorities and on the atom order you "
              "passed in `--nac-face`. What predicts the stereoselectivity is "
              "the **ratio** between the two NAC populations."), "",
              ("| replica | pair | % NAC face + | % NAC face - | ratio | "
              "excess (%) |"),
              "|---|---|---|---|---|---|"] + rows_face + [""]
    return L


def _site_table(res: dict) -> list[str]:
    """Block of the report with the RMSD of the ligand referred to the site
    (C#16)."""
    t = res.get("topology") or {}
    site = t.get("site_residues") or []
    if not site:
        return []
    names = t.get("site_residue_names") or [str(r) for r in site]

    extra = t.get("extra_ligand_masks") or {}
    around = ("any ligand of the set (" + ", ".join(
        [str(t.get("ligand_resname"))] + sorted(extra)) + ")"
        if extra else "the ligand")
    L = ["### Ligand referred to the BINDING SITE (A)", "",
         f"Site = the **{len(site)} protein residues** with some atom closer "
         f"than **{t.get('site_radius')} A** to {around} in the reference: "
         + ", ".join(f"`{n}`" for n in names) + ".", "",]
    if extra:
        L += [("> The site was detected around the WHOLE set, because the "
               "pocket holds all of it. That makes `ligando_sitio` here not "
               "directly comparable with the one of a single-ligand run of "
               "the same protein: the reference frame is not built from the "
               "same residues."), ""]
    L += [
         ("`sitio` is the RMSD of those residues (how much the pocket "
         "deformed) and `ligando_sitio` is that of the ligand measured AFTER "
         "re-aligning on them. The difference with the `ligando` of the table "
         "above -which is measured in the frame of the whole protein- is what "
         "the movement of the rest of the protein contributed. If the global "
         "`ligando` is large and the `ligando_sitio` small, the ligand did not "
         "move: the protein around it did."), "",
         "| replica | metric | mean | sd | min | max | final |",
         "|---|---|---|---|---|---|---|"]
    rows = 0
    for rep, data in res["replicas"].items():
        for k, v in (data.get("rmsd_site") or {}).items():
            if v:
                L.append(f"| {rep} | {k} | {v['mean']} | {v['sd']} | "
                         f"{v['min']} | {v['max']} | {v['final']} |")
                rows += 1
    if not rows:
        return []
    L.append("")
    return L


def _kcal(v, dec: int = 2) -> str:
    """kcal/mol with sensible decimals. 4 decimals in an MM/GBSA energy suggest
    a precision the method does not have."""
    return "-" if v is None else f"{float(v):.{dec}f}"


def _natcontacts_table(res: dict) -> list[str]:
    """Q, non-native contacts and the pairs that are lost the most, per
    replica."""
    if "natcontacts" not in res["analyses"]:
        return []
    c = res.get("natcontacts") or {}
    groups = c.get("groups") or []
    what = (f"within `{groups[0]}`" if len(groups) == 1
            else f"between `{groups[0]}` and `{groups[1]}`" if groups else "")
    L = ["## Native contacts", "",
         (f"Contacts {what} (heavy atoms, cut-off {c.get('distance')} A, "
          f"resoffset: {c.get('resoffset')}). Native = present in the "
          f"reference ({c.get('reference')}). Q = fraction of the native ones "
          "present in each frame (hard cut-off, not the smooth function of "
          "Best et al.)."), "",
         "| replica | N native | Q mean +- sd | Q min | non-native (mean) |",
         "|---|---|---|---|---|"]
    if c.get("warning"):
        L[4:4] = [f"**Careful:** {c['warning']}", ""]
    lost = []
    for rep, data in res["replicas"].items():
        nc = data.get("natcont") or {}
        q = nc.get("q") or {}
        nn = nc.get("non_native") or {}
        if q:
            L.append(f"| {rep} | {nc.get('n_native')} | {q['mean']} +- "
                     f"{q['sd']} | {q['min']} | {nn.get('mean', '-')} |")
        else:
            L.append(f"| {rep} | {nc.get('n_native', 0)} | - | - | "
                     f"{nn.get('mean', '-')} |")
        if nc.get("warning"):
            lost.append(f"- **{rep}**: {nc['warning']}")
        elif nc.get("pairs"):
            lost.append(f"- **{rep}**: " + ", ".join(
                f"{p['res1']}-{p['res2']} ({p['retention']})"
                for p in nc["pairs"][:8]))
    if lost:
        L += ["", ("Residue pairs that lose the most native contacts (in "
                   "brackets, the mean fraction of the time their native "
                   "contacts are kept):"), ""] + lost
    L.append("")
    return L


def _mmgbsa_table(res: dict, mg: dict | None = None) -> list[str]:
    """Block of the report with the MM/GBSA and, attached, its caveats (C#17).

    `mg` is the block to write; by default `res["mmgbsa"]`. With
    `--analyze-ligand each` there is one per analyte and the title says which
    molecule the dG is of."""
    mg = (res.get("mmgbsa") or {}) if mg is None else mg
    if not mg.get("replicas"):
        return []

    who = mg.get("analyte")
    L = ["## MM/GBSA (kcal/mol)" + (f" - analyte {who}" if who else ""), "",
         ("> **This is not a binding free energy.** Read the warnings below "
         "BEFORE quoting any of these numbers."), "",
         f"GB model `igb={mg.get('igb')}` with radii `{mg.get('radii')}`, "
         f"salt {mg.get('saltcon')} M, "
         + ("all the frames" if mg.get("interval", 1) == 1
            else f"1 of every {mg['interval']} frames")
         + ". Single trajectory; the receptor includes the cofactor"
         + "".join(f", {k} `{m}`" for k, m in
                   (mg.get("receptor_others") or {}).items())
         + ".", ""]
    # --extra-ligand (F325): on which side of the dG the rest of the set went.
    # It is a declared choice, not a measurement, so it goes into the report
    # and not only into the log.
    side = mg.get("extra_ligands_in")
    if side:
        L += [("> **Several ligands in the same site (`--extra-ligand`).** "
               + ("The analyte is the WHOLE SET (`--mmgbsa-extra-ligand "
                  f"ligand`, ligand mask `{mg.get('ligand')}`): this dG is "
                  "that of the set binding together, not that of either "
                  "molecule on its own."
                  if side == "ligand" else
                  "The other ligand(s) of the set were left on the RECEPTOR "
                  "side (`--mmgbsa-extra-ligand receptor`, the default), so "
                  f"the analyte is only `{mg.get('ligand')}` and this dG "
                  "includes its interaction with them inside the receptor "
                  "term: it is **not** the dG of a run without the other "
                  "ligand. And because they are part of the receptor, look "
                  "at their RMSD (`ligando_<RESNAME>`) first: if one of them "
                  "LEAVES the site during the MD, the receptor is not the "
                  "same from one frame to the next and this dG mixes two "
                  "states.")
               + " There is no published decomposition of the energy per "
                 "ligand of a co-docked set, and none is invented here."), ""]

    # --- components per replica ---
    # The internal terms (BOND, ANGLE, DIHED, 1-4) cancel EXACTLY in the
    # single-trajectory approximation, because the receptor and the ligand are
    # taken from the same frames of the complex. They come out as 0.000 in every
    # replica and take up half the table: they are left out and the reason is
    # given.
    names, zeros = [], []
    for data in mg["replicas"].values():
        for k in (data.get("components") or {}):
            if k not in names and k not in zeros:
                vals = [abs((d.get("components") or {}).get(k, {})
                            .get("mean", 0.0))
                        for d in mg["replicas"].values()]
                (zeros if max(vals, default=0.0) < 1e-3 else names).append(k)
    if names:
        L += ["| replica | " + " | ".join(names) + " |",
              "|---" * (len(names) + 1) + "|"]
        for rep, data in mg["replicas"].items():
            comp = data.get("components") or {}
            L.append(f"| {rep} | " + " | ".join(
                _kcal(comp.get(n, {}).get("mean")) for n in names)
                + " |")
        L.append("")
    if zeros:
        L += ["Left out: " + ", ".join(f"`{n}`" for n in zeros)
              + ". They are the internal terms, and in the single-trajectory "
                "approximation they cancel **exactly** (receptor and ligand "
                "come from the same frames of the complex). Their being zero "
                "is the check that the calculation was set up properly.",
              ""]

    # --- the error bar, which is the point ---
    L += ["### The error MMPBSA.py reports is underestimated", "",
          ("The `Std. Err. of Mean` of MMPBSA.py divides by `sqrt(n_frames)` "
          "assuming that the frames are independent. They are not. Here it is "
          "recomputed with block averaging on the per-frame series "
          "(`mmgbsa/rep*/energies_per_frame.csv`):"), "",
          ("| replica | DELTA TOTAL | sem of MMPBSA.py | corrected sem | g | "
          "effective n |"),
          "|---|---|---|---|---|---|"]
    for rep, data in mg["replicas"].items():
        comp = data.get("components") or {}
        key = next((k for k in comp if k.upper().startswith("DELTA TOTAL")),
                   None)
        sem_mm = comp.get(key, {}).get("sem_mmpbsa") if key else None
        pf = data.get("per_frame") or {}
        L.append(f"| {rep} | {_kcal(data.get('delta_total'))} | "
                 f"{_kcal(sem_mm, 3)} | {_kcal(pf.get('sem'), 3)} | "
                 f"{pf.get('g', '-')} | {pf.get('n_effective', '-')} |")
    L.append("")

    across = mg.get("across_replicas") or {}
    if across:
        line = (f"**Across the {across['n_replicas']} replicas**: "
                f"{_kcal(across['mean'])} ± {_kcal(across['sem'])} kcal/mol, "
                f"CI95 (t) [{_kcal(across['ci95_t'][0])}, "
                f"{_kcal(across['ci95_t'][1])}], observed range "
                f"[{_kcal(across['range'][0])}, {_kcal(across['range'][1])}]. "
                "**This is the error that has to be reported.**")
        # how much larger the spread between replicas is than the one inside a
        # single replica: almost always several times, and that is the lesson of
        # the method
        within = [(d.get("per_frame") or {}).get("sem")
                  for d in mg["replicas"].values()]
        within = [x for x in within if x]
        if within and across["sem"] > 0:
            ratio = across["sem"] / (sum(within) / len(within))
            if ratio >= 1.5:
                line += (f" It is {ratio:.0f} times larger than the error "
                         "inside one replica: averaging more frames of the "
                         "same trajectory does not bring it down, more "
                         "replicas are needed.")
        L += [line, ""]

    L += ["### What can and cannot be concluded", ""]
    L += [f"{i}. {c}" for i, c in enumerate(mg.get("caveats", []), 1)]
    L.append("")
    return L


def _convergence_table(res: dict) -> list[str]:
    """Block of the report with the error bars (C#15)."""
    conv = res.get("convergence") or {}
    if not conv:
        return []
    L = ["## Convergence and uncertainty", ""]

    across = conv.get("across_replicas") or {}
    if across:
        n_reps = max(v["n_replicas"] for v in across.values())
        L += [f"### Between replicas (n = {n_reps})", "",
              ("The error that matters for comparing TWO systems is this one, "
              "not the one inside a single replica: a trajectory can be "
              "perfectly converged within its own minimum and still not "
              "represent the system."), "",
              ("Both intervals are given on purpose. With few replicas the "
              "percentile bootstrap cannot go outside the observed range (that "
              "is a property of the method, not of the system), so it "
              "underestimates; the t interval widens as it should and is the "
              "honest reading. `CV` is the relative standard deviation between "
              "replicas: if it goes above ~30 % in the observable you care "
              "about, that observable is not measured yet."), "",
              ("| observable | mean | sd | CI95 (t) | CI95 (bootstrap) | CV % "
              "| per replica |"),
              "|---|---|---|---|---|---|---|"]
        for name, v in across.items():
            per_rep = ", ".join(f"{x}" for x in v["per_replica"].values())
            L.append(
                f"| {name} | {v['mean']} | {v['sd']} | "
                f"[{v['ci95_t'][0]}, {v['ci95_t'][1]}] | "
                f"[{v.get('ci_lo', '-')}, {v.get('ci_hi', '-')}] | "
                f"{v.get('cv_pct', '-')} | {per_rep} |")
        L.append("")
    if conv.get("replicas_warning"):
        L += [f"> {conv['replicas_warning']}", ""]

    within = conv.get("within_replica") or {}
    if within:
        L += [("### Independent samples within each replica "
              "(block averaging)"), "",
              ("The frames of an MD are correlated: `n` frames are not `n` data "
              "points. `g` is the statistical inefficiency (how many frames per "
              "independent sample) and `effective n = n/g` is the number of "
              "data points there really are. `naive sem` is `sd/sqrt(n)`, which "
              "is what comes out if you forget about this; `sem` is the "
              "corrected one."),
              "",
              ("| replica | observable | n | mean | naive sem | sem | g | "
              "effective n |"),
              "|---|---|---|---|---|---|---|---|"]
        for rep, obs in within.items():
            for name, v in obs.items():
                bound = "plateau" in v and v["plateau"] is not True
                L.append(
                    f"| {rep} | {name} | {v['n']} | {v['mean']} | "
                    f"{v['naive_sem']} | {v['sem']} | "
                    f"{'≥' if bound else ''}{v['g']} | "
                    f"{'≤' if bound else ''}{v['n_effective']} |")
        L += ["", ("The full curve (sem as a function of the block size) is in "
              "`data/block_averaging.dat`: it is the figure an error bar is "
              "justified with, and it has to FLATTEN OUT. If it is still rising "
              "at the largest block, the real error is larger than the one in "
              "the table."), ""]

    po = conv.get("per_observable") or {}
    if po:
        L += ["### Per observable", "",
              ("The between-replica interval with its n, next to the "
              "statistical inefficiency `g` and the independent samples `n/g` "
              "of each replica (Grossfield et al., LiveCoMS 1:5067, 2019). No "
              "verdict: the numbers are reported as they come. A `-` is an "
              "observable with no time series of its own."), "",
              ("| observable | n replicas | mean | CI95 (t) | g per replica "
              "| effective n per replica | total effective n |"),
              "|---|---|---|---|---|---|---|"]
        any_bounds = False
        for name, v in po.items():
            ic = v.get("ci95_t") or ["-", "-"]
            sp = set(v.get("no_plateau") or [])
            any_bounds = any_bounds or bool(sp)
            g = ", ".join(f"{'≥' if r in sp else ''}{x}"
                          for r, x in v["g_per_replica"].items()) or "-"
            ne = ", ".join(f"{'≤' if r in sp else ''}{x}"
                           for r, x in v["n_effective_per_replica"].items()
                           ) or "-"
            tot = v["n_effective_total"]
            tot = "-" if tot is None else f"{'≤' if sp else ''}{tot}"
            L.append(f"| {name} | {v['n_replicas']} | {v['mean']} | "
                     f"[{ic[0]}, {ic[1]}] | {g} | {ne} | {tot} |")
        L.append("")
        if any_bounds:
            L += [("`≥`/`≤`: in that replica the block averaging curve was "
                  "still rising at the largest block (>= 10 blocks), or it had "
                  "no points to evaluate it, so `g` is a lower bound and `n/g` "
                  "an upper bound (F139); the real number of independent "
                  "samples can be quite a bit smaller."), ""]
        L += [("A `g` without a mark passed the plateau criterion (molechestra's "
              "own, see Method), it is not exact: the criterion can also accept "
              "a curve that has not flattened out yet. The curve is in "
              "`data/block_averaging.dat`."), ""]
    met = conv.get("method") or {}
    if met:
        L += ["Method: " + "; ".join(f"{k}: {v}" for k, v in met.items())
              + ".", ""]

    cc = conv.get("cosine_content") or {}
    if cc:
        pcs = sorted({k for v in cc.values() for k in v},
                     key=lambda s: int(s[2:]))
        L += ["### Cosine content of the principal components", "",
              ("A random diffusion -that is, insufficient sampling- produces "
              "principal components that are literally cosines (Hess, 2000). A "
              "high value does NOT say that there is an interesting collective "
              "motion: it says that the PCA is describing a random walk. Above "
              f"**{cv.COSINE_SUSPICIOUS}** the mode cannot be interpreted as a "
              "conformational transition."), "",
              "| replica | " + " | ".join(pcs) + " |",
              "|---" * (len(pcs) + 1) + "|"]
        for rep, v in cc.items():
            L.append(f"| {rep} | " +
                     " | ".join(str(v.get(p, "-")) for p in pcs) + " |")
        L.append("")
    return L


def _log_summary(cfg: AnaCfg, res: dict) -> None:
    """The most important part, on the console, without having to open any
    file."""
    LOG.info("-" * 68)
    for rep, data in res.get("replicas", {}).items():
        bb = (data.get("rmsd_bb") or {}).get("bb")
        if bb:
            LOG.info("analyze: %s backbone RMSD  mean %.2f A  max %.2f A",
                     rep, bb["mean"], bb["max"])
        for k, v in (data.get("rmsd_lig") or {}).items():
            if v:
                LOG.info("analyze: %s RMSD %-12s mean %.2f A  max %.2f A",
                         rep, k, v["mean"], v["max"])
        rmsf = data.get("rmsf")
        if rmsf:
            LOG.info("analyze: %s mean RMSF %.2f A (max %.2f)",
                     rep, rmsf["mean"], rmsf["max"])
        for k, v in (data.get("dist") or {}).items():
            if v:
                LOG.info("analyze: %s %s = %.2f +- %.2f A | %.1f %% of the "
                         "time < %.1f A", rep, k, v["mean"], v["sd"],
                         v.get("pct_below_cutoff", 0.0), cfg.nac_cutoff)
        nc = data.get("natcont") or {}
        if nc.get("q"):
            LOG.info("analyze: %s native contacts Q = %.3f +- %.3f "
                     "(min %.3f, N = %d); non-native %.1f on average",
                     rep, nc["q"]["mean"], nc["q"]["sd"], nc["q"]["min"],
                     nc["n_native"], (nc.get("non_native") or {}).get(
                         "mean", 0.0))
        elif nc.get("warning"):
            LOG.warning("analyze: %s native contacts: %s", rep, nc["warning"])
    pca = res.get("pca") or {}
    for m in pca.get("modes", []):
        LOG.info("analyze: PCA mode %d -> %.1f %% of the variance "
                 "(cumulative %.1f %%)", m["mode"], m["pct_variance"],
                 m["pct_cumulative"])
    for c in res.get("clusters_lig", [])[:5]:
        LOG.info("analyze: ligand cluster %d -> %d frames (%.1f %%)",
                 c["cluster"], c["frames"], 100 * c["fraction"])
    LOG.info("-" * 68)

    # scientific warnings: what has to be looked at before believing the result
    for rep, data in res.get("replicas", {}).items():
        for k, v in (data.get("rmsd_lig") or {}).items():
            if v and k.startswith("ligando") and v["max"] > 5.0:
                LOG.warning(
                    "analyze: %s the ligand reaches %.1f A of RMSD with respect "
                    "to the initial pose: check whether it dissociated (look at "
                    "the series in data/%s_rmsd_lig.dat and at the clusters).",
                    rep, v["max"], rep)
        # C#16: the global RMSD of the ligand can be inflated by the movement
        # of the protein, not by that of the ligand
        glob = (data.get("rmsd_lig") or {})
        loc = (data.get("rmsd_site") or {})
        for k, v in glob.items():
            if not (v and k.startswith("ligando")):
                continue
            vl = loc.get(k.replace("ligando", "ligando_sitio"))
            if not vl:
                continue
            diff = v["mean"] - vl["mean"]
            if diff >= 1.0:
                LOG.warning(
                    "analyze: %s the %s has RMSD %.2f A in the frame of the "
                    "whole protein but %.2f A referred to the site: %.2f A of "
                    "that difference comes from the movement of the REST of the "
                    "protein, not from the ligand. Use the value referred to "
                    "the site.",
                    rep, k, v["mean"], vl["mean"], diff)
            elif diff <= -1.0:
                LOG.warning(
                    "analyze: %s the %s moves MORE with respect to the site "
                    "(%.2f A) than with respect to the whole protein (%.2f A): "
                    "the pocket is rearranging together with the ligand. Look "
                    "at the RMSD of 'sitio' as well.",
                    rep, k, vl["mean"], v["mean"])
        for k, v in (data.get("nac") or {}).items():
            over = v.get("distance_only_overestimate")
            if over is not None and over >= 10.0:
                LOG.warning(
                    "analyze: %s in %s, looking at the distance alone gave "
                    "%.1f %% of productive geometry but with the angle it is "
                    "%.1f %%: the distance alone overestimated by %.1f points.",
                    rep, k, v["pct_dist_ok"], v["pct_nac"], over)
            if "face_ratio" in v and v.get("face_excess_pct", 0) >= 50:
                LOG.info(
                    "analyze: %s in %s the reactive conformations prefer one "
                    "face (%.0f %% excess, ratio %s): that is a prediction of "
                    "stereoselectivity, check it against the experiment.",
                    rep, k, v["face_excess_pct"], v["face_ratio"])
        for k, v in (data.get("dist") or {}).items():
            pct = (v or {}).get("pct_below_cutoff")
            if pct is not None and pct < 10.0:
                LOG.warning(
                    "analyze: %s the reactive distance %s is below %.1f A only "
                    "%.1f %% of the time: the geometry is NOT productive. The "
                    "starting pose from the docking may be badly chosen.",
                    rep, k, cfg.nac_cutoff, pct)

    _log_mmgbsa(res)
    for _rn, mg in sorted((res.get("mmgbsa_extra_lig") or {}).items()):
        _log_mmgbsa(res, mg)
    _log_convergence(res)


def _log_mmgbsa(res: dict, mg: dict | None = None) -> None:
    """The number, its real error, and the reminder that it is not a dG.

    With `--analyze-ligand each` it is called once per analyte (F422), and the
    line says which molecule each dG is of."""
    mg = (res.get("mmgbsa") or {}) if mg is None else mg
    if not mg.get("replicas"):
        return
    who = f" [{mg['analyte']}]" if mg.get("analyte") else ""
    LOG.info("-" * 68)
    for rep, data in mg["replicas"].items():
        pf = data.get("per_frame") or {}
        LOG.info("analyze: MM/GBSA%s %s  DELTA TOTAL = %s kcal/mol  "
                 "(corrected sem %s, g = %s)", who, rep,
                 data.get("delta_total"), pf.get("sem"), pf.get("g"))
        comp = data.get("components") or {}
        key = next((k for k in comp if k.upper().startswith("DELTA TOTAL")),
                   None)
        sem_mm = comp.get(key, {}).get("sem_mmpbsa") if key else None
        if sem_mm and pf.get("sem") and pf["sem"] > 2 * sem_mm:
            LOG.warning(
                "analyze: %s the error MMPBSA.py prints (%.2f) underestimates "
                "the real one (%.2f) by a factor of %.0f: it assumes "
                "independent frames and they are not (g = %.0f). Report the "
                "corrected one.",
                rep, sem_mm, pf["sem"], pf["sem"] / sem_mm, pf.get("g", 1))
    across = mg.get("across_replicas") or {}
    if across:
        LOG.info("analyze: MM/GBSA across replicas = %.2f +- %.2f kcal/mol, "
                 "CI95 [%.2f, %.2f]", across["mean"], across["sem"],
                 across["ci95_t"][0], across["ci95_t"][1])
        if across.get("spread", 0) >= 5.0:
            LOG.warning(
                "analyze: the MM/GBSA varies %.1f kcal/mol between replicas "
                "(%.1f to %.1f). That spread is larger than most of the "
                "differences one wants to measure between ligands.",
                across["spread"], across["range"][0], across["range"][1])
    LOG.warning("analyze: reminder - MM/GBSA is not a binding free energy. The "
                "absolute value is not quoted; it is only good for comparing "
                "similar ligands with the same protocol.")


def _log_convergence(res: dict) -> None:
    """The error bars on the console, and the warnings of insufficient
    sampling."""
    conv = res.get("convergence") or {}
    if not conv:
        return
    across = conv.get("across_replicas") or {}
    for name, v in across.items():
        LOG.info("analyze: %-34s %.3f +- %.3f  CI95 [%.3f, %.3f]  (n=%d)",
                 name, v["mean"], v["sem"], v["ci95_t"][0], v["ci95_t"][1],
                 v["n_replicas"])
    LOG.info("-" * 68)

    # 1. spread between replicas: what stops two systems being compared
    for name, v in across.items():
        lo, hi = v["ci95_t"]
        if v["mean"] > 0 and lo <= 0 <= hi:
            LOG.warning(
                "analyze: %s = %.3f but its CI95 [%.3f, %.3f] INCLUDES ZERO: "
                "with these replicas the observable cannot be told apart from "
                "zero, so it cannot be told apart from that of another system "
                "either.",
                name, v["mean"], lo, hi)
            continue
        cv_pct = v.get("cv_pct")
        if cv_pct is not None and cv_pct >= 30.0 and v["mean"] != 0:
            LOG.warning(
                "analyze: %s varies by %.0f %% between replicas (%.3f to "
                "%.3f). With that spread it CANNOT be compared against another "
                "system: more replicas or more time are needed.",
                name, cv_pct, v["range"][0], v["range"][1])

    # 2. effective samples: an average over 5 independent data points
    for rep, obs in (conv.get("within_replica") or {}).items():
        for name, v in obs.items():
            if v.get("n_effective", 1e9) < 10 and v.get("sd", 0) > 0:
                LOG.warning(
                    "analyze: %s %s has %d frames but only %.1f INDEPENDENT "
                    "samples (g = %.0f): the average is held up by very few "
                    "data points.",
                    rep, name, v["n"], v["n_effective"], v["g"])

    # 3. cosine content: the PCA may be describing a random walk
    for rep, v in (conv.get("cosine_content") or {}).items():
        for pc, c in v.items():
            if c >= cv.COSINE_SUSPICIOUS:
                LOG.warning(
                    "analyze: %s the %s has cosine content %.2f: that "
                    "'collective mode' is random diffusion, not a "
                    "conformational transition. The trajectory is too short to "
                    "interpret it.", rep, pc, c)


def _markdown_gamd(gm: dict) -> list[str]:
    """The GaMD section goes AT THE TOP: everything that follows without
    reweighting is biased, and that has to be read before the numbers."""
    L = ["## GaMD: reweighting (2nd-order cumulants)", "",
         ("> The trajectory is NOT in the Boltzmann ensemble. The tables below "
         "(RMSD, distances, raw %NAC, clusters, PCA) describe the BIASED "
         "trajectory: they are good for seeing which states are visited, not "
         "how much each one weighs. The reweighted populations are the ones in "
         "this section."), "",
         (f"- Temperature {gm['temperature_K']:g} K, ntwx {gm['ntwx']}, "
         f"production from frame {gm['production_first_frame']}."), "",
         ("| replica | sigma(dV) kcal/mol | sigma(dV) kT | skewness | "
         "anharmonicity | reliable |"),
         "|---|---|---|---|---|---|"]
    for rep, r in gm["replicas"].items():
        d = r["dV"]
        L.append(f"| {rep} | {d.get('sd_kcal', '-')} | "
                 f"{d.get('sd_kT', '-')} | {d.get('skewness', '-')} | "
                 f"{d.get('anharmonicity', '-')} | "
                 f"{'yes' if d.get('reliable', True) else '**NO**'} |")
    L.append("")
    pairs = sorted({p for r in gm["replicas"].values() for p in r["nac"]})
    if pairs:
        L += ["| pair | replica | biased %NAC | reweighted %NAC |",
              "|---|---|---|---|"]
        for p in pairs:
            for rep, r in gm["replicas"].items():
                v = r["nac"].get(p)
                if v:
                    L.append(f"| {p} | {rep} | {v['pct_nac_biased']} | "
                             f"**{v['pct_nac_reweighted']}** |")
        L.append("")
    for p, e in (gm.get("nac_reweighted_across_replicas") or {}).items():
        L.append(f"- {p}: reweighted %NAC across replicas = "
                 f"{e.get('mean')} (CI95 {e.get('ci95_t')})")
    if gm.get("pmf_pca"):
        L.append(f"- Reweighted PC1-PC2 PMF: `{gm['pmf_pca']}`; along each "
                 "reactive distance: `data/gamd_pmf_<pair>_repN.dat`.")
    for a in gm.get("warnings", []):
        L.append(f"- **Warning:** {a}")
    L.append("")
    return L


def _noise_note(res: dict, key: str, n_clusters: int) -> list[str]:
    """F947: the frames that did NOT go into any cluster.

    With hieragglo and kmeans every frame lands in a cluster and the
    fractions add up to 1, which is what a reader of these tables has learnt.
    DBSCAN and DPeaks label the sparse frames as NOISE (cluster -1): the
    fractions then add up to less than 1 and nothing in the table said so.
    """
    n = (res.get("clusters_noise") or {}).get(key)
    if not n or not n_clusters:
        return []
    return [f"**{n} frame(s) ended up as noise** (cluster -1 in the .dat): "
            "they reached no cluster of the chosen density, are NOT in this "
            "table and are why the fractions do not add up to 1.", ""]


def _extra_cluster_tables(res: dict) -> list[str]:
    """--extra-ligand: one clustering table per OTHER ligand of the set.

    cpptraj already wrote `clust_lig_<RESNAME>_summary.dat`; without this the
    binding modes of every ligand but the main one stayed out of the report.
    """
    L: list[str] = []
    for rn, rows in sorted((res.get("clusters_extra_lig") or {}).items()):
        L += [f"## Clusters of the extra ligand {rn} (binding modes)", "",
              "| cluster | frames | fraction | internal RMSD |",
              "|---|---|---|---|"]
        for c in rows:
            L.append(f"| {c['cluster']} | {c['frames']} | "
                     f"{c['fraction']} | {c.get('avg_dist', '-')} |")
        L += ["", f"Representatives in PDB: `clusters_lig_{rn}/`.", ""]
        L += _noise_note(res, rn, len(rows))
    return L


def _preparation_lines(prep: dict) -> list[str]:
    """What the analyses were measured ON, when it is not the usual thing.

    Only what DIFFERS from the default preparation (F990-F995). Writing the
    defaults of every run into every report is noise; a run that kept its
    water, or was imaged around another anchor, or fitted on other atoms, is
    another measurement and the tables do not show it."""
    if not prep:
        return []
    out = []
    water = str(prep.get("keep_water") or "")
    if water and not water.startswith("stripped"):
        out.append(f"- **Solvent kept**: {water}")
        if prep.get("keep_water_warning"):
            out.append(f"  - {prep['keep_water_warning']}")
    if prep.get("autoimage", "autoimage") != "autoimage":
        out.append(f"- Imaging: `{prep['autoimage']}`"
                   + (f" ({prep['autoimage_anchor_reason']})"
                      if prep.get("autoimage_anchor_reason") else ""))
    for key, label, default in (("fit_mask", "Fit atoms", "@CA,C,N"),
                                ("rmsf_mask", "RMSF atoms", "@CA"),
                                ("pca_mask", "PCA atoms", "@CA"),
                                ("rmsd_atoms", "RMSD atoms (nofit)", "&!@/H"),
                                ("contact_atoms", "Contact atoms", "&!@/H")):
        if prep.get(key) and prep[key] != default:
            out.append(f"- {label}: `{prep[key]}`")
    if prep.get("fits_mass_weighted") is False:
        out.append("- The fits are **not** mass-weighted (`--no-fit-mass`)")
    if prep.get("rmsd_reference", "start") != "start":
        # the line above says which structure --ref gave; with --rmsd-ref it
        # is NOT what the rmsd series were measured against, and the two read
        # as a contradiction unless this says what each one is for
        what = {"average": "the average structure of each replica",
                "first": "the first frame of each replica",
                "previous": "the previous frame"}.get(
                    prep["rmsd_reference"], prep["rmsd_reference"])
        out.append(f"- The `rmsd` series are measured against {what} "
                   f"(`--rmsd-ref {prep['rmsd_reference']}`); the reference "
                   f"above is still what the binding site, the native "
                   f"contacts, the PCA and the clustering use")
    if prep.get("extra_reference"):
        out.append(f"- Extra reference (series `bb_xtal`): "
                   f"`{Path(prep['extra_reference']).name}`")
    return out


def _ligand_choice_lines(res: dict) -> list[str]:
    """Which ligand of the set each single-ligand number is about, and which
    one was left out (F420/F421).

    Without this the reader of a multi-ligand run cannot tell whether the
    contacts, the hydrogen bonds or the dG belong to one molecule or the
    other, and a table of the set would pass for a table of the main
    ligand."""
    t = res.get("topology") or {}
    extra = t.get("extra_ligand_masks") or {}
    left_out = t.get("excluded_ligands") or []
    analytes = t.get("analytes") or []
    if not extra and not left_out:
        return []
    L = []
    for rn, m in sorted(extra.items()):
        L.append(f"- Extra ligand: {rn} `{m}` (`--extra-ligand`)")
    if left_out:
        L.append("- Left out (`--exclude-ligand " + " ".join(left_out)
                 + "`): " + ", ".join(left_out)
                 + ". They do not define the binding site and they are not "
                   "the analyte, so no contacts, hydrogen bonds, reactive "
                   "distance or MM/GBSA of their own. They are still in the "
                   "system - in the prmtop, in the trajectory and in the "
                   "RECEPTOR of the MM/GBSA - so they do keep their RMSD "
                   "(`ligando_<RESNAME>`) and their clustering: that is what "
                   "says whether they stayed where they were put. In "
                   "`md-inputs` they are also free of the positional "
                   "restraints during minimisation, heating and "
                   "equilibration.")
    if len(analytes) > 1:
        L.append("- Analyte of the contacts, hydrogen bonds, reactive "
                 "distance and MM/GBSA: **each ligand on its own** "
                 "(`--analyze-ligand each`): " + ", ".join(analytes)
                 + ". The first one keeps the names of a single-ligand run; "
                   "the others carry their resname.")
    elif analytes and extra:
        L.append(f"- Analyte of the contacts, hydrogen bonds, reactive "
                 f"distance and MM/GBSA: **{analytes[0]}** "
                 "(`--analyze-ligand`). The other ligands of the set stay in "
                 "the system and keep their own RMSD and clustering.")
    return L


def _markdown(cfg: AnaCfg, res: dict) -> str:
    """SUMMARY.md: the report that gets read, with the per-replica tables."""
    L = [f"# MD analysis - {res['system']}", ""]
    L.append(f"- Topology: `{Path(res['prmtop']).name}`")
    L.append(f"- Replicas: {res['n_replicas']}")
    fpr = res.get("frames_per_replica")
    if isinstance(fpr, dict):
        # F358: per replica; the same number for all of them is written once
        fpr = (next(iter(fpr.values())) if len(set(fpr.values())) == 1
               else ", ".join(f"{r} {n}" for r, n in fpr.items()))
    if fpr:
        L.append(f"- Frames analysed per replica: {fpr} "
                 f"(stride {res['stride']}, frames "
                 f"{res.get('start_frame', 1)} to "
                 f"{res.get('stop_frame', 'last')} of each replica)")
    L.append(f"- RMSD reference: `{Path(res['reference']).name}`"
             if res["reference"] != "first frame"
             else "- RMSD reference: first frame of each replica")
    L += _preparation_lines(res.get("preparation") or {})
    t = res["topology"]
    L.append(f"- Protein: `{t['protein_mask']}` ({t['n_protein_res']} "
             f"residues, {t['n_chains']} chain(s))")
    if t["cofactor_resname"]:
        L.append(f"- Cofactor: {t['cofactor_resname']} `{t['cofactor_mask']}`")
    if res.get("no_ligand"):
        L.append("- Ligand: none (system built without a ligand, "
                 "`--no-ligand`)")
        for name, reason in (res.get("omitted_no_ligand") or {}).items():
            L.append(f"  - `{name}` left out: {reason}")
    else:
        L.append(f"- Ligand: {t['ligand_resname']} `{t['ligand_mask']}`")
    L += _ligand_choice_lines(res)
    L.append(f"- Analyses: {', '.join(res['analyses'])}")
    L.append("")
    # F461: FIRST of everything. Whether the ligand was still in the site when
    # production started decides what every number below is about, so it does
    # not go at the end of the report where nobody scrolls.
    if res.get("site_check"):
        from .. import sitecheck
        L += sitecheck.report_lines(res["site_check"])
    if res.get("bilayer_area"):
        from . import bilayer
        L += bilayer.report_lines(res["bilayer_area"])
    if res.get("gamd"):
        L += _markdown_gamd(res["gamd"])

    # --- RMSD ---
    if "rmsd" in res["analyses"]:
        L += ["## RMSD (A)", "",
              "| replica | metric | mean | sd | min | max | final |",
              "|---|---|---|---|---|---|---|"]
        for rep, data in res["replicas"].items():
            for block in ("rmsd_bb", "rmsd_complex", "rmsd_lig",
                          "rmsd_site"):
                for k, v in (data.get(block) or {}).items():
                    if not v:
                        continue
                    L.append(f"| {rep} | {k} | {v['mean']} | {v['sd']} | "
                             f"{v['min']} | {v['max']} | {v['final']} |")
        L.append("")
        L += _site_table(res)
        L += ["### Radius of gyration of the protein (A)", "",
              ("`rog` is the radius of gyration; `rog[Max]` the maximum "
              "distance from an atom to the centre of mass (it is not a second "
              "radius of gyration)."), "",
              "| replica | metric | mean | sd | min | max |",
              "|---|---|---|---|---|---|"]
        for rep, data in res["replicas"].items():
            for k, v in (data.get("radgyr") or {}).items():
                if v:
                    L.append(f"| {rep} | {k} | {v['mean']} | {v['sd']} | "
                             f"{v['min']} | {v['max']} |")
        L.append("")

    # --- RMSF ---
    if "rmsf" in res["analyses"]:
        L += ["## Per-residue RMSF (A)", "",
              "| replica | mean | max | most mobile residues |",
              "|---|---|---|---|"]
        for rep, data in res["replicas"].items():
            r = data.get("rmsf") or {}
            if not r:
                continue
            mobile = ", ".join(
                f"{x['residue']} ({x['rmsf']})"
                for x in (data.get("rmsf_most_mobile") or [])[:5])
            L.append(f"| {rep} | {r['mean']} | {r['max']} | {mobile} |")
        L.append("")

    # --- reactive distance ---
    if "dist" in res["analyses"]:
        L += ["## Reactive distance (A)", "",
              f"Productive geometry threshold: **{cfg.nac_cutoff} A**.", "",
              "| replica | pair | mean | sd | min | max | % < threshold |",
              "|---|---|---|---|---|---|---|"]
        for rep, data in res["replicas"].items():
            for k, v in (data.get("dist") or {}).items():
                if not v:
                    continue
                L.append(f"| {rep} | {k} | {v['mean']} | {v['sd']} | "
                         f"{v['min']} | {v['max']} | "
                         f"{v.get('pct_below_cutoff', '-')} |")
        L.append("")
        L += _nac_table(res)

    # --- PCA ---
    if "pca" in res["analyses"] and res.get("pca", {}).get("modes"):
        pca = res["pca"]
        L += ["## PCA (CA, all the replicas together)", "",
              (f"Total variance (trace of the covariance): "
              f"**{pca.get('total_variance')} A^2**. The percentages are over "
              f"THAT total variance, not over the sum of the computed modes."),
              "",
              "| mode | eigenvalue (A^2) | % variance | % cumulative |",
              "|---|---|---|---|"]
        for m in pca["modes"]:
            L.append(f"| PC{m['mode']} | {m['eigenvalue']} | "
                     f"{m['pct_variance']} | {m['pct_cumulative']} |")
        L += ["",
              (f"The {pca.get('n_eigenvalues_computed')} computed modes cover "
              f"{pca.get('pct_covered_by_computed')} % of the total "
              f"variance."),
              "",
              ("The replicas are projected into a COMMON space on purpose: that "
              "is how you see whether they explore the same conformational "
              "subspace or whether each one stays in its own mode."),
              "",
              ("The raw projections of each frame onto PC1..PCn are in "
              "`data/pca_projection.dat` (one column per mode): that is what "
              "has to be plotted (e.g. a 2D histogram of PC1 vs PC2) to see the "
              "conformational landscape."),
              "",
              ("The modes are also in `data/pca_modes.nmd`, in NMD format: it "
              "opens with the NMWiz plugin of VMD and animates the motion of "
              "each principal component."), ""]

    # --- clusters ---
    for key, title in (("clusters_lig", "Clusters of the ligand (binding modes)"),
                       ("clusters_bb", "Clusters of the backbone")):
        if res.get(key):
            L += [f"## {title}", "",
                  "| cluster | frames | fraction | internal RMSD |",
                  "|---|---|---|---|"]
            for c in res[key]:
                L.append(f"| {c['cluster']} | {c['frames']} | "
                         f"{c['fraction']} | {c.get('avg_dist', '-')} |")
            folder = ("clusters_lig" if key == "clusters_lig"
                      else "clusters_bb")
            L += ["", f"Representatives in PDB: `{folder}/`.", ""]
            L += _noise_note(res, key, len(res[key]))
    L += _extra_cluster_tables(res)

    # --- contacts ---
    if "contacts" in res["analyses"]:
        L += ["## Residues in contact with the ligand (< 4.5 A)", "",
              ("In brackets, the cumulative contact: the sum, over the atom "
              "pairs, of the fraction of frames in contact. It is NOT a "
              "fraction of time (it can go above 1): it weighs at once how much "
              "time and how many atoms."), ""]
        for rep, data in res["replicas"].items():
            cont = data.get("contacts") or []
            if cont:
                L.append(f"- **{rep}**: " + ", ".join(
                    f"{c['residue']} ({c['frac_total']})"
                    for c in cont[:12]))
            # --analyze-ligand each: the contacts of the other ligands of the
            # set are their own question
            for rn, rows in sorted(
                    (data.get("contacts_extra_lig") or {}).items()):
                L.append(f"- **{rep} / {rn}**: " + ", ".join(
                    f"{c['residue']} ({c['frac_total']})"
                    for c in rows[:12]))
        L.append("")

    # --- native contacts ---
    L += _natcontacts_table(res)

    # --- hbonds ---
    if "hbonds" in res["analyses"]:
        L += ["## Hydrogen bonds (highest occupancy)", "",
              "`donor -> acceptor (occupancy %, mean distance A)`.", ""]
        for rep, data in res["replicas"].items():
            blocks = [("", data.get("hbonds") or {})]
            blocks += [(f" {rn}", b) for rn, b in sorted(
                (data.get("hbonds_extra_lig") or {}).items())]
            for who, block in blocks:
                for label, hb in block.items():
                    if hb:
                        L.append(f"- **{rep} /{who} {label}**: " + "; ".join(
                            f"{h['donor']} -> {h['acceptor']} "
                            f"({h['occupancy_pct']} %, {h['mean_dist']} A)"
                            for h in hb[:6]))
        L.append("")

    # --- mmgbsa (one block per analyte, F422) ---
    L += _mmgbsa_table(res)
    for _rn, mg in sorted((res.get("mmgbsa_extra_lig") or {}).items()):
        L += _mmgbsa_table(res, mg)

    # --- convergence ---
    L += _convergence_table(res)

    L += ["---", "",
          ("Raw data in `data/`, cpptraj scripts in `cpptraj/` (each `.in` can "
          "be re-run by hand), trajectories without solvent `rep*_strip.nc`."),
          ""]
    return "\n".join(L)
