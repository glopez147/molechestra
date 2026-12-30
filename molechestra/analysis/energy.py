"""analysis/energy.py

MM-GBSA: prepare the topologies with ante-MMPBSA.py, run MMPBSA.py per replica
and summarise.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .. import convergence as cv
from .. import mmgbsa
from ..errors import PreflightError, StageError
from ..paths import legacy
from ..shell import run_script, which
from .cpptraj import _q, _rel
from .fingerprint import file_sig, forget, stale_reason, write_fingerprint
from .legacy_keys import modernise_mmgbsa_params
from .topology import _mask

if TYPE_CHECKING:  # only for the type annotations
    from .config import AnaCfg

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Which molecule is the analyte (--extra-ligand, F325)                         #
# --------------------------------------------------------------------------- #
def mmgbsa_ligand_mask(cfg: AnaCfg, analyte: str | None = None
                       ) -> tuple[str, dict]:
    """(mask of the ligand, {resname: mask} of the other ligands of the set,
    which are left in the receptor) for the single-trajectory MM/GBSA.

    `analyte` is which ligand of the set the dG is of (--analyze-ligand); by
    default the first one of `cfg.analytes`, which with a single ligand is the
    only one there is.

    DECLARED DECISION, no source. With `--extra-ligand` there are two or more
    different molecules in the same site and Vina scores the SET: nobody
    publishes a decomposition of that dG per ligand, and molechestra does not invent
    one. So the side the other ligands go to is CHOSEN and written down:

      * `receptor` (default): the analyte is the molecule of `--smiles` and the
        rest of the set is part of the receptor. CAREFUL: this is NOT the dG of
        a single-ligand run of the same protein. That receptor is a DIFFERENT
        receptor: the ligand-ligand interaction lives in the complex and in no
        free term, so it enters the dG, and the desolvation is another one.
        A number computed this way can be set beside the one of the SAME
        analyte in another run of the same set with the same protocol, not
        against a run without the other ligand, and not against the dG of the
        other molecule of the set (that one has a different receptor: see
        `MmgbsaRun`). It is the default only because the analyte stays being
        the molecule the run is about.
      * `ligand`: the analyte is the whole set, which binds as a unit. The
        ligand-ligand interaction cancels between the complex and the free
        ligand terms, and the dG is that of the SET against the protein. It is
        not the dG of either molecule on its own.

    Neither of the two is "the binding energy of the ligand in the presence of
    the other": that would need a separate-trajectory or an alchemical scheme.
    """
    t = cfg.topo
    if not t.extra_ligands:
        return t.mask_ligand, {}
    mode = getattr(cfg, "mmgbsa_extra_ligand", "receptor")
    if mode == "ligand":
        # the analyte is the measured set; a ligand left out with
        # --exclude-ligand is still physically there, so it is receptor and
        # has to be named as such
        measured = set(t.included_ligands)
        return t.mask_ligand_set, {
            rn: t.mask_of_ligand(rn) for rn in t.ligand_resnames
            if rn not in measured}
    rn = (analyte or (cfg.analytes[0] if getattr(cfg, "analytes", None)
                      else t.lig_resname))
    rn = str(rn).upper()
    return t.mask_of_ligand(rn), {
        o: t.mask_of_ligand(o) for o in t.ligand_resnames if o != rn}


def warn_about_the_set(cfg: AnaCfg, analyte: str | None = None) -> None:
    """What has to be said out loud when the site holds more than one ligand.

    Two things, and the second one is physics, not bookkeeping (scientific
    review of 2026-11-24): with the extra ligand on the RECEPTOR side, the
    receptor is only well defined while that ligand stays where it was put. If
    it leaves the site during the MD, the 'environment' is not the same from
    one frame to the next and the single-trajectory dG mixes two states. The
    RMSD series of that ligand is the thing to look at before quoting the
    number, and `analyze` already computes it.
    """
    t = cfg.topo
    if not t.extra_ligands:
        return
    mode = getattr(cfg, "mmgbsa_extra_ligand", "receptor")
    analyte = str(analyte or (cfg.analytes[0] if getattr(cfg, "analytes", None)
                              else t.lig_resname)).upper()
    names = ", ".join(rn for rn in t.ligand_resnames if rn != analyte)
    LOG.warning(
        "analyze: --extra-ligand: the dG is computed with the other "
        "ligand(s) of the set (%s) on the %s side (--mmgbsa-extra-ligand). "
        "Vina scores the SET and there is no published decomposition per "
        "ligand: this is a declared choice, not a measurement. With "
        "'receptor' the number is the dG of %s in that environment -NOT the "
        "dG of a run without the other ligand-; with 'ligand' it is the dG "
        "of the whole set.", names, mode, analyte)
    if mode == "receptor":
        LOG.warning(
            "analyze: before quoting that dG, look at the RMSD of %s "
            "(ligando_<RESNAME> in rep*_rmsd_lig.dat): it is part of the "
            "receptor, so if it LEAVES the site during the MD the receptor "
            "stops being the same from one frame to the next and the dG "
            "mixes two states.", names)


def mmgbsa_params(cfg: AnaCfg, analyte: str | None = None) -> dict:
    """What the MM/GBSA cache is keyed by. Changing any of these changes the
    dG, so a cached result computed with others cannot be reused."""
    lig_mask, extra_in_receptor = mmgbsa_ligand_mask(cfg, analyte)
    others = {k: _mask(v) for k, v in sorted(cfg.topo.others.items())}
    others.update(extra_in_receptor)
    params = {"igb": cfg.igb, "saltcon": cfg.saltcon,
              "interval": cfg.mmgbsa_interval, "decomp": cfg.mmgbsa_decomp,
              "ligand": lig_mask, "radii": mmgbsa.radii_for(cfg.igb),
              "receptor_others": others}
    if cfg.topo.extra_ligands:
        params["extra_ligands_in"] = getattr(cfg, "mmgbsa_extra_ligand",
                                             "receptor")
        # WHICH molecule of the set this dG is of (F420). It is part of the
        # key: a cached dG of the other ligand is another number.
        params["analyte"] = (
            "the whole set" if params["extra_ligands_in"] == "ligand"
            else str(analyte or (cfg.analytes[0] if getattr(cfg, "analytes",
                                                            None)
                                 else cfg.topo.lig_resname)).upper())
    return params


@dataclass(frozen=True)
class MmgbsaRun:
    """One MM/GBSA calculation: ONE analyte, its own topologies and its own
    folder.

    With `--analyze-ligand each` there is one of these per ligand of the set,
    each with the OTHER ligands in its receptor. They are two separate dG of
    two separate analytes, NOT two halves of one dG: nobody published a
    decomposition of the energy of a co-docked set per molecule and molechestra
    does not invent one (see `mmgbsa_ligand_mask`).

    Nor are they comparable WITH EACH OTHER: each one has a DIFFERENT receptor
    (the one that holds the other ligand), so their difference is not a
    selectivity and their order is not an affinity ranking. What a dG can be
    set beside is the dG of the SAME analyte in another run of the same set
    with the same protocol."""
    resname: str
    lig_mask: str
    extra_in_receptor: dict
    outdir: Path
    params: dict
    #: '' for the main ligand (the historic names), '_<RESNAME>' otherwise
    tag: str


def mmgbsa_runs(cfg: AnaCfg) -> list[MmgbsaRun]:
    """The MM/GBSA calculations this run asks for, in order.

    One, as always, unless `--analyze-ligand each` asked for one per ligand.
    With `--mmgbsa-extra-ligand ligand` there is a single analyte -the set-
    and the choice of ligand does not apply."""
    t = cfg.topo
    mode = getattr(cfg, "mmgbsa_extra_ligand", "receptor")
    analytes = list(getattr(cfg, "analytes", None)
                    or ([t.lig_resname] if t.ligand else []))
    if t.extra_ligands and mode == "ligand":
        analytes = analytes[:1]            # the analyte is the whole set
    out = []
    for rn in analytes:
        set_mode = bool(t.extra_ligands) and mode == "ligand"
        tag = "" if set_mode else t.series_tag(rn)
        lig_mask, in_receptor = mmgbsa_ligand_mask(cfg, rn)
        out.append(MmgbsaRun(
            # in set mode the analyte is NOT that molecule: saying its
            # resname in the log would be false (the mask is the whole set)
            resname="the whole set" if set_mode else str(rn).upper(),
            lig_mask=lig_mask,
            extra_in_receptor=in_receptor,
            outdir=cfg.outdir / f"mmgbsa{tag}",
            params=mmgbsa_params(cfg, rn), tag=tag))
    return out


# --------------------------------------------------------------------------- #
# mmgbsa (outside 'all')                                                       #
# --------------------------------------------------------------------------- #
def _ana_mmgbsa(cfg: AnaCfg) -> None:
    """Single-trajectory MM/GBSA with MMPBSA.py, one replica at a time.

    Per replica and not with all of them together because the spread BETWEEN
    replicas is precisely what has to be reported (§C#15): averaging the three
    at once would hide the only honest error we have.

    It reuses what `analyze` already did: the topology without solvent and the
    stripped trajectories. The only new thing is splitting the topology into
    receptor and ligand, which `ante-MMPBSA.py` does."""
    t = cfg.topo
    if not t.ligand and not t.extra_ligands:
        LOG.warning("analyze: the system has no ligand: there is no binding to "
                    "compute, skipping MM/GBSA.")
        return
    for b in ("MMPBSA.py", "ante-MMPBSA.py", "parmed", "sander"):
        if not which(b):
            raise PreflightError(
                f"[analyze] {b} is not on the PATH; it is needed for "
                "--analyses mmgbsa.\n"
                "  It comes with AmberTools: 'conda activate molechestra' and "
                "'source $CONDA_PREFIX/amber.sh'.")

    LOG.warning("analyze: MM/GBSA is NOT a binding free energy. Read the "
                "warnings of the summary before quoting any number.")

    runs = mmgbsa_runs(cfg)
    if len(runs) > 1:
        LOG.warning(
            "analyze: --analyze-ligand each: %d separate MM/GBSA, one per "
            "ligand (%s), each with the OTHER ligand(s) of the set in ITS "
            "receptor. They are the dG of %d different analytes, NOT the "
            "pieces of one dG: there is no published decomposition of the "
            "energy of a co-docked set per molecule.",
            len(runs), ", ".join(r.resname for r in runs), len(runs))
        LOG.warning(
            "analyze: and they are NOT comparable with each other either: "
            "each dG has a different receptor (the one holding the other "
            "ligand), so the difference between them is not a selectivity "
            "and their order is not an affinity ranking.")
    for run in runs:
        _one_mmgbsa(cfg, run)


def _one_mmgbsa(cfg: AnaCfg, run: MmgbsaRun) -> None:
    """The MM/GBSA of ONE analyte (see `_ana_mmgbsa`)."""
    t = cfg.topo
    out = run.outdir
    out.mkdir(parents=True, exist_ok=True)
    radii = mmgbsa.radii_for(cfg.igb)

    # The results are cached, so WITH WHICH parameters they were computed has to
    # be stored: otherwise changing --igb or --mmgbsa-interval and running again
    # would reuse the old ones and the report would describe a protocol that was
    # not used. That is a fake methods section, which is worse than not having
    # the number.
    # what goes into the receptor besides protein and cofactor (crystal metals,
    # prosthetic groups): it changes the physics of the dG, so it goes into the
    # cache and into the report (F120)
    lig_mask, extra_in_receptor = run.lig_mask, run.extra_in_receptor
    others = {k: _mask(v) for k, v in sorted(t.others.items())}
    others.update(extra_in_receptor)
    params = run.params
    params_path = out / "params.json"
    previous = {}
    if params_path.exists():
        try:
            previous = json.loads(params_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
        # F281: a params.json written before 2026-11-23 has Spanish keys
        # ('ligando', 'receptor_otros'); without translating them the cache
        # would look different and the whole MM/GBSA would be recomputed
        previous = modernise_mmgbsa_params(previous)
    # F420 + review of 2026-11-26: 'analyte' is a NEW key. A cache written
    # before it exists is not a different calculation, and recomputing every
    # old multi-ligand MM/GBSA over a key that was not there is exactly the
    # cost F281 avoided. The FOLDER already pins the analyte (`mmgbsa/` is the
    # main ligand or the set; another analyte lives in `mmgbsa_<RESNAME>/`),
    # so comparing without it is safe: any real change still shows up in the
    # masks, the igb, the radii or the interval.
    compare = ({k: v for k, v in params.items() if k != "analyte"}
               if previous and "analyte" not in previous else params)
    redo = cfg.force or (bool(previous) and previous != compare)
    if previous and previous != compare:
        changes = ", ".join(
            f"{k}: {previous.get(k)} -> {compare[k]}"
            for k in compare if previous.get(k) != compare[k])
        LOG.warning("analyze: the cached MM/GBSA was computed with other "
                    "parameters (%s); recomputing it.", changes)
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")
    # the "receptor" is everything that is not the ligand: protein + cofactor +
    # the 'others' of the solute (crystal metals...). The cofactor is part of
    # the site, not of the analyte
    extra = "".join(f" + {k} {m}" for k, m in others.items())

    LOG.info("analyze: MM/GBSA igb=%d, saltcon=%.3f M, radii %s, "
             "1 of every %d frames; analyte %s %s, receptor = the rest "
             "(protein + cofactor%s) -> %s/",
             cfg.igb, cfg.saltcon, radii, cfg.mmgbsa_interval, run.resname,
             lig_mask, extra, out.name)
    warn_about_the_set(cfg, run.resname)
    if others:
        LOG.warning("analyze: the receptor of the MM/GBSA includes %s. If the "
                    "ligand touches them (e.g. it coordinates a non-bonded "
                    "metal), that interaction enters the dG as non-bonded and "
                    "with GB, which describe it badly: declare it and look at "
                    "the decomposition.", ", ".join(others))

    # --- topologies of the complex, the receptor and the ligand ---
    # a cache made before 2026-11-22 has complejo.prmtop/ligando.prmtop: it is
    # reused as it is; when they are rebuilt it is with the new names
    comp = legacy(out / "complex.prmtop")
    rec = out / "receptor.prmtop"
    lig = legacy(out / "ligand.prmtop")
    # F294: the topologies come from strip.prmtop; if that one was redone
    # (another prmtop, another mask) these are from the old one
    topo_src = topologies_source(cfg)
    topo_cache = out / "complex.prmtop"
    rebuild = redo or not (comp.exists() and rec.exists() and lig.exists())
    if not rebuild:
        reason = stale_reason(topo_cache, topo_src)
        if reason:
            LOG.warning("analyze: the MM/GBSA topologies are not reused: %s. "
                        "Rebuilding them.", reason)
            rebuild = True
    if rebuild:
        comp, lig = out / "complex.prmtop", out / "ligand.prmtop"
        # The complex is NOT made by ante-MMPBSA.py: that one only writes the
        # complex if you pass it a SOLVATED prmtop with -s, and ours already
        # comes stripped (it is the strip.prmtop the whole of analyze uses). It
        # is built in two steps, and both are needed:
        #
        #   1. cpptraj 'parmbox nobox'. strip.prmtop keeps the BOX (IFBOX=2,
        #      the truncated octahedron): 'parmstrip' takes out the solvent but
        #      not the box information. mmpbsa_py_energy aborts with
        #      "gb>0 is incompatible with periodic boundary conditions".
        #   2. parmed 'changeRadii'. The Born radii have to match the igb;
        #      tleap leaves mbondi (the one for igb=1) and using it with igb=2
        #      or 5 computes the solvation with ANOTHER model without anything
        #      failing.
        #
        # The receptor and the ligand are taken by ante-MMPBSA.py from the
        # already fixed complex, so they inherit both things.
        no_box = out / "complex_no_box.prmtop"
        cpptraj_in = out / "no_box.in"
        cpptraj_in.write_text(
            f"parm {_rel(cfg.strip_prmtop, cfg.work)}\n"
            "parmbox nobox\n"
            f"parmwrite out {_rel(no_box, cfg.work)}\nquit\n",
            encoding="utf-8", newline="\n")
        parmed_in = out / "radii.in"
        parmed_in.write_text(
            f"changeRadii {radii}\nparmout {comp}\ngo\n",
            encoding="utf-8", newline="\n")
        log = out / "topologies.log"
        sh = (
            "export LC_ALL=C\n"
            # neither parmed nor ante-MMPBSA.py overwrite: if something was
            # left from an earlier run (or from one that failed halfway) they
            # abort with "FileExists ... not overwriting"
            f"rm -f {_q(comp)} {_q(rec)} {_q(lig)} {_q(no_box)}\n"
            f"{cfg.cpptraj} -i {_q(cpptraj_in)} 2>&1 | tee {_q(log)}\n"
            f"parmed -p {_q(no_box)} -i {_q(parmed_in)} "
            f"2>&1 | tee -a {_q(log)}\n"
            f"ante-MMPBSA.py -p {_q(comp)} "
            f"-r {_q(rec)} -l {_q(lig)} -n {_q(lig_mask)} --radii={radii} "
            f"2>&1 | tee -a {_q(log)}\n")
        forget(topo_cache)
        run_script(sh, stage="analyze", work=cfg.work,
                   name="analyze_07_mmgbsa_topologies", amber=True,
                   tag="mmgbsa topologies")
        for topo_out in (comp, rec, lig):
            if not topo_out.exists() or topo_out.stat().st_size == 0:
                raise StageError(
                    f"[analyze] {topo_out.name} was not generated. Check "
                    f"{log}.\n"
                    f"  The ligand mask was {lig_mask}.")
        write_fingerprint(topo_cache, topo_src)

    input_file = out / "mmgbsa.in"
    input_file.write_text(
        mmgbsa.mmgbsa_input(igb=cfg.igb, saltcon=cfg.saltcon,
                            interval=cfg.mmgbsa_interval,
                            decomp=cfg.mmgbsa_decomp),
        encoding="utf-8", newline="\n")

    # --- one run per replica ---
    for i in range(1, cfg.n_reps + 1):
        rep_dir = out / f"rep{i}"
        rep_dir.mkdir(exist_ok=True)
        final = rep_dir / "FINAL_RESULTS_MMPBSA.dat"
        src = replica_source(cfg, i, params, comp, rec, lig)
        if final.exists() and final.stat().st_size > 0 and not redo:
            reason = stale_reason(final, src)
            if not reason:
                LOG.info("analyze: MM/GBSA rep%d already computed - reused", i)
                continue
            # F294: the 2 ns MM/GBSA of P6 was reported for the 10 ns MD
            LOG.warning("analyze: MM/GBSA rep%d is not reused: %s. "
                        "Recomputing it.", i, reason)
        LOG.info("analyze: MM/GBSA rep%d (it runs sander on every frame; this "
                 "takes a while)", i)
        deo = (f"-deo {_q(rep_dir / 'decomp_per_frame.csv')} "
               if cfg.mmgbsa_decomp else "")
        # MMPBSA.py leaves rubbish in the cwd, so it runs inside its own folder;
        # that is why every path it gets is absolute
        sh = (
            "export LC_ALL=C\n"
            f"cd {_q(rep_dir)}\n"
            f"MMPBSA.py -O -i {_q(input_file)} "
            f"-o {_q(final)} "
            f"-eo {_q(rep_dir / 'energies_per_frame.csv')} {deo}"
            f"-cp {_q(comp)} -rp {_q(rec)} -lp {_q(lig)} "
            f"-y {_q(cfg.strip_traj(i).resolve())} "
            f"2>&1 | tee {_q(rep_dir / 'mmgbsa.log')}\n")
        forget(final)
        # MMPBSA.py -O overwrites FINAL_RESULTS, but if it dies before writing
        # it the old one would stay there looking like a result
        final.unlink(missing_ok=True)
        run_script(sh, stage="analyze", work=cfg.work,
                   name=f"analyze_07_mmgbsa_rep{i}", amber=True,
                   tag=f"mmgbsa rep{i}")
        if not final.exists() or final.stat().st_size == 0:
            raise StageError(
                f"[analyze] MMPBSA.py left no results for rep{i}. Check "
                f"{rep_dir / 'mmgbsa.log'}.")
        _clean_mmgbsa(rep_dir)
        write_fingerprint(final, src)


def topologies_source(cfg: AnaCfg) -> dict:
    """What the complex/receptor/ligand topologies are built from (F294)."""
    return {"strip_prmtop": file_sig(cfg.strip_prmtop, cfg.work)}


def replica_source(cfg: AnaCfg, i: int, params: dict, comp: Path, rec: Path,
                   lig: Path) -> dict:
    """What the MM/GBSA of replica i is computed from (F294): its stripped
    trajectory, the three topologies and the parameters. Redoing the strip of
    that replica changes its fingerprint, so the MM/GBSA follows."""
    return {"trajectory": file_sig(cfg.strip_traj(i), cfg.work),
            "complex": file_sig(comp, cfg.work),
            "receptor": file_sig(rec, cfg.work),
            "ligand": file_sig(lig, cfg.work),
            "params": params}


#: leftovers MMPBSA.py drops that are of no use afterwards. `reference.frc`
#: weighs as much as the whole trajectory (152 MB per replica in 3ZDN) and
#: `keep_files=0` does not delete it, so it went straight to the data store.
MMGBSA_LEFTOVERS = ("_MMPBSA_*", "reference.frc")


def _clean_mmgbsa(rep_dir: Path) -> None:
    """Deletes the intermediate files after a successful run."""
    freed = 0
    for pattern in MMGBSA_LEFTOVERS:
        for f in rep_dir.glob(pattern):
            if f.is_file():
                freed += f.stat().st_size
                f.unlink()
    if freed > 1e6:
        LOG.info("analyze: %s freed from intermediate files of MMPBSA.py in "
                 "%s", f"{freed / 1e6:.0f} MB", rep_dir.name)


def _summarise_mmgbsa(cfg: AnaCfg, run: MmgbsaRun | None = None) -> dict:
    """Reads the output of MMPBSA.py and gives it the right error bar.

    The 'Std. Err. of Mean' of MMPBSA.py divides by sqrt(n_frames) assuming
    independent frames. They are not. With the per-frame series (`-eo`) it is
    recomputed with block averaging, which is the only defensible thing."""
    base = run.outdir if run is not None else cfg.outdir / "mmgbsa"
    if not base.exists():
        return {}
    # the parameters come from params.json -what was REALLY run- and not from
    # cfg, so that the report never describes a protocol that was not used
    params = {"igb": cfg.igb, "saltcon": cfg.saltcon,
              "radii": mmgbsa.IGB_RADII.get(cfg.igb),
              "interval": cfg.mmgbsa_interval}
    pj = base / "params.json"
    if pj.exists():
        try:
            params.update(modernise_mmgbsa_params(
                json.loads(pj.read_text(encoding="utf-8"))))
        except json.JSONDecodeError:
            pass
    res: dict = dict(params)
    caveats = list(mmgbsa.CAVEATS)
    from ..s09_tleap import has_c4
    if cfg.prmtop.exists() and has_c4(cfg.prmtop):
        # F105: sander with GB gives the same energy with and without the C4
        # (measured in the review with 2AHJ_A: identical VDWAALS), and
        # strip.prmtop goes without it
        caveats.append(
            "The system uses the 12-6-4 in its metal ions, but the MM/GBSA "
            "(GB) does NOT include the C4 term: the ion-environment "
            "interaction is the 12-6 of those same parameters, not the one of "
            "the MD.")
    res.update({"caveats": caveats, "replicas": {}})
    totals: dict[str, float] = {}
    for i in range(1, cfg.n_reps + 1):
        rep_dir = base / f"rep{i}"
        final = rep_dir / "FINAL_RESULTS_MMPBSA.dat"
        if not final.exists():
            continue
        comp = mmgbsa.parse_final(
            final.read_text(encoding="utf-8", errors="replace"))
        if not comp:
            LOG.warning("analyze: could not read the components of %s", final)
            continue
        rep: dict = {"components": comp}
        key = next((k for k in comp if k.upper().startswith("DELTA TOTAL")),
                   None)
        if key:
            rep["delta_total"] = comp[key]["mean"]
            totals[f"rep{i}"] = comp[key]["mean"]

        csv_path = legacy(rep_dir / "energies_per_frame.csv")
        if csv_path.exists():
            series = mmgbsa.parse_per_frame(
                csv_path.read_text(encoding="utf-8", errors="replace"))
            b = cv.block_analysis(series)
            if b:
                b.pop("curve", None)
                rep["per_frame"] = b
        res["replicas"][f"rep{i}"] = rep

    if len(totals) >= 2:
        res["across_replicas"] = cv.summary_across_replicas(
            totals, n_boot=cfg.n_boot)
    return res
