"""analysis/config.py

The configuration of an 'analyze' run (AnaCfg). It is built ONCE from the
flags, from the system's state.json and from the files on disk (trajectories,
reference).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .. import convergence as cv
from .. import mmgbsa
from ..context import Ctx
from ..context import no_ligand as _no_ligand
from ..errors import PreflightError, StageError
from ..shell import which
from . import clustering, imaging, masks, solvent
from .clustering import ClusterCfg
from .imaging import ImageCfg
from .masks import MaskCfg
from .solvent import WaterCfg
from .constants import (
    ANALYSES,
    EXTRA,
    NAC_CUTOFF,
    NC_DISTANCE_CPPTRAJ,
    SINGLE_LIGAND_ANALYSES,
    SITE_RADIUS,
    parse_analyses,
)
from .topology import (
    map_topology,
    protein_molecules,
    parse_angle_range,
    parse_atom_tuples,
    parse_reactive_pairs,
    parse_residue_list,
)

if TYPE_CHECKING:  # only for the type annotations
    from .topology import TopoMap

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Configuration of the analysis run                                            #
# --------------------------------------------------------------------------- #
@dataclass
class AnaCfg:
    work: Path
    outdir: Path
    prmtop: Path
    #: the chunks of each replica. Normally just one, but with --chunk-ns a
    #: replica is md.001.nc, md.002.nc, ... and they have to be loaded TOGETHER.
    #: A lone element (Path) is wrapped in __post_init__, so the rest of the
    #: module has a single shape to look at.
    trajs: list
    ref: Path | None
    analyses: list[str]
    stride: int
    start: int
    stop: str
    topo: TopoMap
    cof_reactive: str | None
    lig_reactive: str | None
    nac_cutoff: float
    clusters: int
    pca_modes: int
    cluster_bb: bool
    sieve: int
    cpptraj: str
    force: bool
    #: F940: WHICH clustering and with what (analysis/clustering.py). It is
    #: the authority: `clusters` and `sieve` above are kept because half the
    #: test suite builds an AnaCfg with them, and `__post_init__` keeps the
    #: three in step so there is still ONE value for each.
    cluster: ClusterCfg | None = None
    explicit_pairs: list = field(default_factory=list)
    #: bootstrap resamplings across replicas (C#15)
    n_boot: int = cv.N_BOOT
    #: MM/GBSA parameters (C#17), only used with --analyses mmgbsa
    igb: int = mmgbsa.DEFAULT_IGB
    saltcon: float = mmgbsa.DEFAULT_SALTCON
    mmgbsa_interval: int = 1
    mmgbsa_decomp: bool = False
    #: --extra-ligand: on which side of the dG the OTHER ligands of the set go
    #: ('receptor' = environment, the default; 'ligand' = the analyte is the
    #: whole set). It is a DECLARED decision, with no source: Vina scores the
    #: set and nobody published a decomposition per ligand (F325).
    mmgbsa_extra_ligand: str = "receptor"
    #: --exclude-ligand (F421): ligands of the set left OUT of what is
    #: measured. They are still in the system; see `multilig.excluded`.
    excluded_ligands: list = field(default_factory=list)
    #: --analyze-ligand (F420/F422): which ligand(s) of the set the analyses
    #: that measure ONE molecule are about (contacts, hbonds, reactive
    #: distance, MM/GBSA), in order. The FIRST one keeps the names of a
    #: single-ligand run; the others carry their resname.
    analytes: list = field(default_factory=list)
    #: --extra-lig-reactive: {RESNAME: atom} of the ligands of the set that are
    #: not the main one. Without it, a ligand of the set has no reactive
    #: distance: molechestra does not guess an atom name.
    extra_lig_reactive: dict = field(default_factory=dict)
    #: do not write the HTML report (C#18)
    no_html: bool = False
    #: --gamd: {temp, ntwx, prod_start_step, logs} for the reweighting
    gamd: dict | None = None
    #: the MD ran with ntwprt: the .nc already comes without solvent (D#21)
    traj_without_solvent: bool = False
    #: the cached strip.prmtop came from another mask: redo the reference and
    #: the stripped trajectories as well (F120)
    redo_stripped: bool = False
    #: radius the binding site is detected with (C#16)
    site_radius: float = SITE_RADIUS
    #: residues of the site; they are detected on their own unless passed by hand
    site_residues: list = field(default_factory=list)
    #: angle range of the NAC criterion, or None = distance only (the historic
    #: behaviour)
    nac_angle: tuple[float, float] | None = None
    triplets: list = field(default_factory=list)   # (name, m1, m2, m3)
    reaction: dict | None = None                   # --reaction, resolved
    faces: list = field(default_factory=list)       # (name, m1, m2, m3, m4)
    #: system declared without a ligand (--no-ligand, F167) and what was
    #: therefore not computed: {analysis: reason}
    no_ligand: bool = False
    skipped: dict = field(default_factory=dict)
    #: native contacts (--analyses natcontacts): one or two groups of residues
    #: (prmtop numbers), the cut-off (A) and the cpptraj resoffset (None = the
    #: cpptraj one, which only excludes the contacts inside one and the same
    #: residue)
    nc_groups: list = field(default_factory=list)
    nc_distance: float | None = None
    nc_resoffset: int | None = None
    #: F461: result of the equilibration site check (molechestra/sitecheck.py).
    #: `analyze` fills it in before the analyses and the report puts it at the
    #: top: whether the ligand was still in the site when production started
    #: decides what every number below it is about.
    site_check: dict | None = None
    #: F567: plateau of the xy area of a bilayer (analysis/bilayer.py); None
    #: for a system without a membrane
    bilayer: dict | None = None
    #: F990: what is kept of the solvent (analysis/solvent.py). None = the
    #: default, which strips it, and is what every direct construction gets.
    water: WaterCfg | None = None
    #: F992: the autoimage and its anchor (analysis/imaging.py)
    image: ImageCfg | None = None
    #: F993/F995: which atoms each analysis measures (analysis/masks.py)
    masks: MaskCfg | None = None
    #: the topology carries a lipid bilayer: it decides the autoimage anchor
    membrane: bool = False
    #: in how many MOLECULES of the prmtop the protein comes (None = it could
    #: not be read). The default autoimage anchor is the first of them.
    protein_molecules: int | None = None
    #: F994: what the RMSD is measured against: start (the reference of
    #: --ref, which is the default), average, first or previous
    rmsd_ref: str = "start"
    #: F994: an EXTERNAL structure (a crystal) as an extra RMSD series, with
    #: its own topology and its own mask
    extra_ref: Path | None = None
    extra_ref_parm: Path | None = None
    extra_ref_mask: str | None = None

    def __post_init__(self):
        self.trajs = [[t] if isinstance(t, (str, Path)) else list(t)
                      for t in self.trajs]
        # ONE source of truth each, and a default that is what has always run:
        # an AnaCfg built by hand (half the test suite does) behaves exactly
        # as it did before F990-F995.
        if self.water is None:
            self.water = WaterCfg()
        if self.image is None:
            self.image = ImageCfg(spec=imaging.NONE, resolved=True)
        if self.masks is None:
            self.masks = MaskCfg()
        # ONE source of truth for the clustering (F940). Built here out of
        # `clusters`/`sieve` when nobody passed a ClusterCfg (that is how the
        # tests and any direct construction build one); otherwise the
        # ClusterCfg wins and the two old fields are brought into line.
        if self.cluster is None:
            self.cluster = ClusterCfg(clusters=int(self.clusters),
                                      sieve=int(self.sieve))
        else:
            self.clusters = self.cluster.clusters
            self.sieve = self.cluster.sieve

    @property
    def data(self) -> Path:
        return self.outdir / "data"

    @property
    def scripts(self) -> Path:
        return self.outdir / "cpptraj"

    @property
    def strip_prmtop(self) -> Path:
        return self.outdir / "strip.prmtop"

    @property
    def strip_ref(self) -> Path:
        return self.outdir / "ref_strip.rst"

    def strip_traj(self, i: int) -> Path:
        return self.outdir / f"rep{i}_strip.nc"

    @property
    def n_reps(self) -> int:
        return len(self.trajs)


# --------------------------------------------------------------------------- #
# Building the configuration                                                   #
# --------------------------------------------------------------------------- #
def _mcpb_units(ctx) -> set:
    """Residue units that coordinate a metal built with MCPB (MCPB names them:
    HD1, CY1, GU1...). They are chain: otherwise they would split the
    protein."""
    from ..metal_mcpb import load
    data = load(ctx) or {}
    return {u["unidad"] for u in data.get("unidades", [])}


def _warn_unrestrained(ctx, ref) -> None:
    """F446 (scientific review of 2026-11-28): say that the MD ran with a
    ligand OUT of the positional restraints.

    `md-inputs` records it in `extra.unrestrained_ligands`; until now nobody
    but `export` read it back, so `analyze` reported a trajectory without
    knowing that one molecule had been free to leave the site during the whole
    equilibration while the pocket was held. This closes the loop in the only
    safe direction: `analyze` INFORMS, it decides nothing about the MD.

    The `--ref` caveat is not decoration. With the default reference
    (mini3.rst, before heat and eq) the RMSD series shows that drift; with
    `--ref first` the reference is the first PRODUCTION frame, so a ligand
    that had already left looks small and steady. It is the RESOLVED
    reference that is looked at and not the flag (`ref is None` means 'rms
    first' in cpptraj): `_pick_reference` also falls back to the first frame
    when there is no mini*.rst and no .inpcrd, and the series is just as
    blind there without anyone having asked for it.
    """
    stages = (getattr(getattr(ctx, "state", None), "data", {}) or {}).get(
        "stages", {}) or {}
    free = ((stages.get("md-inputs") or {}).get("extra") or {}).get(
        "unrestrained_ligands") or []
    if not free:
        return
    free = [str(r).upper() for r in free]
    LOG.warning(
        "analyze: this MD was run with --unrestrained-ligand %s: that ligand "
        "had NO positional restraints during minimisation, heating and "
        "equilibration, while the rest of the solute was held. It may have "
        "left the site before production started, so read its RMSD series "
        "(ligando_<RESNAME>) before quoting anything that has it in the "
        "receptor, such as an MM/GBSA dG.", " ".join(free))
    if ref is None:
        LOG.warning(
            "analyze: the RMSD reference of this run is the first PRODUCTION "
            "frame, which hides exactly that: whatever %s did during heating "
            "and equilibration is not in the series. Use the default "
            "reference (mini3.rst, before heat and eq), or --ref <file> with "
            "a structure from before the equilibration, to see it.",
            " ".join(free))


def _note_structure_pose(ctx, ref) -> None:
    """F840: the ligand started from the pose of the input structure
    (--lig-in-str). Its RMSD against that pose is the one against
    <system>.inpcrd: tleap only moves the whole solute rigidly, and the RMSD
    is fitted on the receptor. The default reference (mini3.rst) is already
    minimised."""
    stages = (getattr(getattr(ctx, "state", None), "data", {}) or {}).get(
        "stages", {}) or {}
    src = ((stages.get("placepose") or {}).get("extra") or {}).get(
        "pose_source")
    if not src:
        return
    LOG.info(
        "analyze: the ligand started from the pose of the input structure "
        "(%s %s, --lig-in-str), not from a docking. To measure its RMSD "
        "against that pose and not against the minimised one, pass --ref "
        "<system>.inpcrd (it holds the structure's coordinates, moved "
        "rigidly with the solute by tleap)%s.", src.get("resname"),
        src.get("copy"),
        "" if ref is None or not str(ref).endswith(".inpcrd")
        else "; that is the reference of this run")


def topology_names(ctx) -> dict:
    """What `map_topology` needs to classify the residues of THIS system.

    One function, because two readers need it: `analyze` (through
    `_build_cfg`) and `md-inputs`, which writes it into the site gate of
    `run_replicas.sh` (F595) so that the gate classifies the prmtop exactly
    as the F461 check does, on a machine where there may be no state.json.
    The console first, `state.json` afterwards, as everywhere.
    """
    from .. import multilig
    a = ctx.args
    meta = ctx.state.data.get("meta", {})
    cof_resname = (getattr(a, "cof_resname", None)
                   or getattr(a, "cofactor_lib_resname", None)
                   or meta.get("cofactor_lib_resname")
                   or getattr(a, "cofactor_resname", None))
    if getattr(a, "no_cofactor", False):
        cof_resname = None
    modres_sep = (ctx.state.data.get("stages", {}).get("separate", {})
                  .get("extra", {}).get("modified_residues") or [])
    return {
        "lig_resname": (getattr(a, "lig_resname", None)
                        or getattr(a, "resname", None)
                        or meta.get("ligand_resname") or "LIG"),
        "cof_resname": cof_resname,
        "extra_protein": sorted({m.get("unit") for m in modres_sep
                                 if m.get("unit")} | _mcpb_units(ctx)),
        # --extra-ligand (F325): the OTHER ligands of the set
        "extra_ligands": list(multilig.resnames_in_system(ctx)),
        "require_ligand": not _no_ligand(ctx),
    }


def _build_cfg(ctx: Ctx, *, require_trajs: bool = True) -> AnaCfg:
    """The configuration of an analysis run.

    `require_trajs=False` is for `site-check` (F461), which is answered with
    the `.inpcrd` and the `.rst` of the equilibration: it can be run the
    moment the equilibration ends, before there is a single production frame.
    Everything else -the topology, the ligands of the set, the cpptraj binary-
    is resolved exactly as `analyze` resolves it, so that there is one way of
    reading a system and not two.
    """
    a = ctx.args
    work = ctx.work

    # ---- prmtop ----
    if getattr(a, "prmtop", None):
        prmtop = Path(a.prmtop)
    else:
        cand = sorted(work.glob("*.prmtop"))
        cand = [c for c in cand if c.name != "strip.prmtop"]
        if not cand:
            raise PreflightError(
                f"[analyze] there is no *.prmtop in {work}.\n"
                "  Pass the topology with --prmtop, or run 'analyze' on the "
                "system folder (-o systems/XXX).")
        if len(cand) > 1:
            LOG.warning("analyze: there are %d prmtop in %s; using %s (choose "
                        "with --prmtop)", len(cand), work, cand[0].name)
        prmtop = cand[0]

    # ---- trajectories ----
    gamd = None
    if getattr(a, "gamd", False):
        trajs, gamd = _gamd_trajectories(ctx)
    else:
        trajs = _find_trajs(a, work)
    if not trajs and not require_trajs:
        LOG.info("site-check: there are no production trajectories in %s "
                 "(that is fine: the check is answered with the .inpcrd and "
                 "the .rst of the equilibration).", work)
    elif not trajs:
        raise PreflightError(
            f"[analyze] found no production trajectories in {work}.\n"
            "  'rep*/md.nc' is what is looked for (what 'molechestra run' leaves).\n"
            "  Pass them by hand with --traj rep1/md.nc rep2/md.nc ...\n"
            "  If the MD has not run yet: molechestra run -o " + str(work))

    # ---- resnames ----
    names = topology_names(ctx)
    lig_resname = names["lig_resname"]
    cof_resname = names["cof_resname"]
    # F167: a system declared without a ligand (--no-ligand or state.json) has
    # no LIG, and that is not a badly set resname
    no_lig = not names["require_ligand"]
    if no_lig and getattr(a, "lig_reactive", None):
        raise PreflightError(
            f"[analyze] --lig-reactive {a.lig_reactive}: the system was built "
            "without a ligand (--no-ligand), there is no reactive atom of the "
            "ligand. A cofactor-protein pair is asked for with "
            "--reactive-pair.")
    # --extra-ligand (F325): the OTHER ligands of the set, from the console or
    # from what 'ligprep' recorded in state.json
    from .. import multilig
    extra_ligs = names["extra_ligands"]
    if extra_ligs:
        LOG.info("analyze: the system was built with --extra-ligand: %s. They "
                 "are ligands of the set, not het groups of the crystal.",
                 ", ".join(extra_ligs))
    # --exclude-ligand (F421): checked against the ligands this system
    # DECLARES, before reading the prmtop, so a typo does not come back as a
    # topology error. F446: the console first, `meta` afterwards - the choice
    # is part of the system's history, not of this command line.
    left_out = multilig.excluded_in_system(
        ctx, multilig.ligands_of("" if no_lig else lig_resname, extra_ligs))
    if left_out:
        LOG.warning(
            "analyze: --exclude-ligand %s: that ligand does NOT define the "
            "binding site and cannot be the analyte (no contacts, hydrogen "
            "bonds, reactive distance or MM/GBSA of its own). It is still in "
            "the system -in the prmtop, in the stripped trajectory and, for "
            "the MM/GBSA, in the RECEPTOR- so it keeps its RMSD "
            "(ligando_<RESNAME>) and its clustering: that is what says "
            "whether it stayed where it was put.",
            ", ".join(left_out))
    topo = map_topology(prmtop, lig_resname=lig_resname,
                        cof_resname=cof_resname,
                        extra_protein=set(names["extra_protein"]),
                        extra_ligands=set(extra_ligs),
                        excluded_ligands=set(left_out),
                        require_ligand=not no_lig)
    if no_lig and topo.ligand:
        raise StageError(
            f"[analyze] the system is declared without a ligand (--no-ligand, "
            f"or meta.no_ligand in state.json) but {prmtop.name} has "
            f"{len(topo.ligand)} '{lig_resname}' residue(s).\n"
            "  Either the topology is not the one of this system, or the "
            "residue has the same name as the default ligand: pass another "
            "--lig-resname.")

    # ---- reactive atoms (for the reactive distance) ----
    cof_reactive = (getattr(a, "cof_reactive", None)
                    or _stage_arg(ctx, "placepose", "cof_reactive")
                    or _stage_arg(ctx, "separate", "center_atom")
                    or getattr(a, "center_atom", None))
    lig_reactive = None if no_lig else (
        getattr(a, "lig_reactive", None)
        or _stage_arg(ctx, "placepose", "lig_reactive"))

    # ---- reference ----
    ref = _pick_reference(a, work)
    # F446: after the reference is RESOLVED, because the warning depends on it
    _warn_unrestrained(ctx, ref)
    _note_structure_pose(ctx, ref)          # F840

    # ---- analyses asked for ----
    # One parse, in `constants`, because the window asks it the same question
    # to know which options apply (F1012).
    analyses, by_name = parse_analyses(getattr(a, "analyses", None))

    binary = getattr(a, "cpptraj", None) or _pick_cpptraj()

    from ..paths import subdir
    outdir = subdir(work, getattr(a, "analysis_dir", None), "analysis")

    # F940: the clustering, validated against the cpptraj table BEFORE
    # anything runs (a parameter of the wrong algorithm aborts here). Same
    # for the solvent (F990), the imaging (F992) and the atom selections
    # (F993): everything that can be decided without the topology is decided
    # before a single cpptraj runs.
    cluster = clustering.build(a)
    water = solvent.build(a)
    image = imaging.build(a)
    mask_cfg = masks.build(a)
    rmsd_ref = str(getattr(a, "rmsd_ref", None) or DEFAULT_RMSD_REF)
    if rmsd_ref not in RMSD_REFS:
        raise PreflightError(
            f"--rmsd-ref {rmsd_ref}: " + ", ".join(RMSD_REFS) + ".")
    extra_ref, extra_ref_parm = _extra_reference(a)
    if extra_ref is not None and "rmsd" not in analyses:
        raise PreflightError(
            f"[analyze] --extra-ref {extra_ref} without the rmsd analysis: "
            f"the external structure is ONE MORE RMSD series ('bb_xtal'), so "
            f"with --analyses {','.join(analyses)} it would be read and "
            f"nothing would be measured against it.\n"
            f"  Add rmsd to --analyses (or leave --analyses out, which runs "
            f"all of them).")
    raw_stride = getattr(a, "stride", None)
    stride = int(raw_stride or 1)
    if raw_stride is not None and int(raw_stride) < 1:
        stride = int(raw_stride)
    if stride < 1:
        raise PreflightError(
            f"[analyze] --stride {stride}: it is 'one frame out of every N' "
            f"and the smallest N is 1 (every frame). cpptraj takes it as the "
            f"offset of `trajin` and does not check it.")

    cfg = AnaCfg(
        work=work, outdir=outdir,
        prmtop=prmtop, trajs=trajs, ref=ref, analyses=analyses,
        stride=stride,
        start=int(getattr(a, "start_frame", None)
                  or (gamd or {}).get("first_frame") or 1),
        stop=str(getattr(a, "stop_frame", None) or "last"),
        topo=topo, cof_reactive=cof_reactive, lig_reactive=lig_reactive,
        nac_cutoff=float(getattr(a, "nac_cutoff", None) or NAC_CUTOFF),
        nac_angle=parse_angle_range(getattr(a, "nac_angle", None)),
        cluster=cluster, clusters=cluster.clusters, sieve=cluster.sieve,
        pca_modes=int(getattr(a, "pca_modes", None) or 3),
        cluster_bb=bool(getattr(a, "cluster_backbone", False)),
        cpptraj=binary, force=bool(getattr(a, "force", False)),
        n_boot=int(getattr(a, "bootstrap", None) or cv.N_BOOT),
        site_radius=float(getattr(a, "site_radius", None) or SITE_RADIUS),
        igb=int(getattr(a, "igb", None) or mmgbsa.DEFAULT_IGB),
        gamd=gamd,
        saltcon=float(getattr(a, "saltcon", None)
                      if getattr(a, "saltcon", None) is not None
                      else mmgbsa.DEFAULT_SALTCON),
        mmgbsa_interval=int(getattr(a, "mmgbsa_interval", None) or 1),
        mmgbsa_decomp=bool(getattr(a, "mmgbsa_decomp", False)),
        mmgbsa_extra_ligand=str(getattr(a, "mmgbsa_extra_ligand", None)
                                or "receptor"),
        excluded_ligands=list(left_out),
        extra_lig_reactive=_extra_reactive(ctx, a, extra_ligs),
        no_html=bool(getattr(a, "no_html", False)),
        water=water, image=image, masks=mask_cfg,
        membrane=_is_bilayer(prmtop),
        protein_molecules=protein_molecules(prmtop, topo),
        rmsd_ref=rmsd_ref, extra_ref=extra_ref,
        extra_ref_parm=extra_ref_parm,
        extra_ref_mask=_extra_ref_mask(a),
    )
    solvent.check_against_system(cfg.water, cfg.topo, analyses=cfg.analyses)
    masks.announce(cfg.masks)
    _resolve_analytes(cfg, a)
    if cfg.igb not in mmgbsa.IGB_RADII:
        raise PreflightError(
            f"--igb {cfg.igb} is not supported. Options: "
            + ", ".join(str(k) for k in sorted(mmgbsa.IGB_RADII))
            + " (2 = OBC I, the de facto default for protein-ligand).")
    spec = getattr(a, "site_residues", None)
    if spec:
        cfg.site_residues = parse_residue_list(spec)
    spec = getattr(a, "nac_triplet", None)
    if spec:
        cfg.triplets = parse_atom_tuples(spec, cfg.topo, 3, "--nac-triplet")
    spec = getattr(a, "nac_face", None)
    if spec:
        cfg.faces = parse_atom_tuples(spec, cfg.topo, 4, "--nac-face")
    if cfg.nac_angle and not cfg.triplets:
        raise PreflightError(
            "--nac-angle needs --nac-triplet 'RES@A:RES@B:RES@C' (the angle is "
            "measured at B).\n"
            "  For hydride transfer: "
            "--nac-triplet 'NDP@C4N:NDP@H4N:LIG@C1' --nac-angle 150\n"
            "  For nucleophilic attack (Burgi-Dunitz): --nac-angle 90:130")

    spec = getattr(a, "reactive_pair", None)
    if spec:
        cfg.explicit_pairs = parse_reactive_pairs(spec, topo)

    # F940/F942/F943: what can only be checked once the prmtop has been read
    # (one mask for two ligands, a metric that has no `nofit` where the
    # clustering is measured without fitting)
    clustering.check_against_system(cfg.cluster,
                                    ligands=cfg.topo.ligand_resnames,
                                    cluster_bb=cfg.cluster_bb)

    _native_contacts(cfg, a)
    _apply_reaction(ctx, cfg, a, lig_resname, cof_resname)
    if no_lig:
        _skip_without_ligand(cfg, by_name)
        _no_ligand_site_and_cutoff(cfg, a)
    # last, because it depends on which analyses survived and on whether
    # --reactive-pair / --reaction already named the residues
    _check_the_analyte_was_chosen(cfg, a)
    return cfg


#: what `--rmsd-ref` accepts. 'start' is the reference of `--ref` (the one
#: that has always been used); the other three are cpptraj's own keywords
#: (`help rms`: `first | reference | ref <name> | refindex <#> | previous |
#: reftraj <name>`), plus the two-pass average of its `average` section.
RMSD_REFS: tuple[str, ...] = ("start", "average", "first", "previous")

#: the one that runs without `--rmsd-ref`: what `analyze` has always measured
#: against. Named here so that the window can show it (F1012) instead of
#: opening the field empty.
DEFAULT_RMSD_REF = "start"

#: formats cpptraj can read as a topology AND as coordinates, so an external
#: reference in one of them needs no `--extra-ref-parm`
SELF_DESCRIBING = (".pdb", ".mol2", ".cif", ".pdbqt", ".sdf")


def _extra_reference(a) -> tuple:
    """`--extra-ref` / `--extra-ref-parm` (F994): an EXTERNAL structure (a
    crystal) measured as one more RMSD series.

    It is not the same as `--ref`: that one is stripped with the system's own
    topology and has to BE this system. An external structure has its own
    numbering, so cpptraj needs its topology as well (`reference <filename>
    ... [parm <name>]`)."""
    spec = getattr(a, "extra_ref", None)
    parm = getattr(a, "extra_ref_parm", None)
    if not spec:
        if parm or getattr(a, "extra_ref_mask", None):
            raise PreflightError(
                "[analyze] --extra-ref-parm / --extra-ref-mask describe the "
                "external structure of --extra-ref, and this run has none.")
        return None, None
    path = Path(spec)
    if not path.is_file():
        raise PreflightError(f"[analyze] --extra-ref {path}: it is not there.")
    if parm:
        parm = Path(parm)
        if not parm.is_file():
            raise PreflightError(
                f"[analyze] --extra-ref-parm {parm}: it is not there.")
        return path, parm
    if path.suffix.lower() not in SELF_DESCRIBING:
        raise PreflightError(
            f"[analyze] --extra-ref {path.name}: cpptraj needs a topology to "
            "read a structure, and this format does not carry one.\n"
            "  Pass it with --extra-ref-parm <prmtop|pdb>, or give the "
            "reference as a PDB/mol2 (" + ", ".join(SELF_DESCRIBING) + ").")
    return path, path


def _extra_ref_mask(a) -> str | None:
    """The mask of the external structure, in ITS numbering. cpptraj's `rms`
    takes it as `<refmask>`: "Reference mask; if not specified, use
    <mask>"."""
    spec = getattr(a, "extra_ref_mask", None)
    if not spec:
        return None
    return clustering._check_mask_shape(spec, "--extra-ref-mask")


def _is_bilayer(prmtop: Path) -> bool:
    """Does this topology carry a lipid bilayer? (F992: it decides whether
    the autoimage anchor is measured.)"""
    from .bilayer import _prmtop_is_bilayer
    try:
        return bool(_prmtop_is_bilayer(prmtop))
    except (OSError, ValueError, StageError):
        return False


def _extra_reactive(ctx: Ctx, a, extra_ligs: list) -> dict:
    """{RESNAME: atom} of the ligands of the set that are not the main one.

    The console first and `state.json` afterwards, exactly like
    --lig-reactive and --cof-reactive: `placepose` already records
    --extra-lig-reactive (it is in STAGE_ARGS), and `analyze` runs months
    later without it on the command line. Until the review of 2026-11-26 only
    the console was read, so the reactive distance of the other ligand was
    silently lost on re-entry (F422)."""
    from .. import multilig
    asked = multilig.reactive_atoms(a, declared=extra_ligs)
    if asked or not extra_ligs:
        return asked
    saved = _stage_arg(ctx, "placepose", "extra_lig_reactive")
    if not saved:
        return {}
    if isinstance(saved, str):
        saved = [saved]
    out = multilig.reactive_atoms_from(
        saved, {str(r).upper() for r in extra_ligs})
    if out:
        LOG.info("analyze: reactive atom of the other ligand(s) of the set "
                 "from state.json (placepose --extra-lig-reactive): %s",
                 ", ".join(f"{k}@{v}" for k, v in sorted(out.items())))
    return out


def _resolve_analytes(cfg: AnaCfg, a) -> None:
    """Which ligand(s) of the set the single-ligand analyses are about.

    `--analyze-ligand` decides; with a single ligand there is nothing to
    decide and it is that one. The ORDER matters: the first analyte keeps the
    file names and the summary keys of a single-ligand run."""
    from .. import multilig
    measured = cfg.topo.included_ligands
    chosen = multilig.analyte(a, measured, left_out=cfg.excluded_ligands)
    if (chosen == multilig.EACH and "mmgbsa" in cfg.analyses
            and cfg.mmgbsa_extra_ligand == "ligand"):
        raise PreflightError(
            "[analyze] --analyze-ligand each asks for ONE dG per ligand "
            "(each molecule as the analyte, the rest of the set in its "
            "receptor) and --mmgbsa-extra-ligand ligand asks for the dG of "
            "the whole SET as a single analyte. They are different analytes "
            "and molechestra does not merge them: there is no published way of "
            "splitting the dG of a co-docked set per molecule.\n"
            "  Either --analyze-ligand each with --mmgbsa-extra-ligand "
            "receptor, or the set as the analyte with --analyze-ligand "
            f"{measured[0] if measured else 'RESNAME'}.")
    if chosen == multilig.EACH:
        cfg.analytes = list(measured)
    elif chosen:
        cfg.analytes = [chosen]
    else:
        cfg.analytes = list(measured)
    if len(cfg.analytes) > 1:
        LOG.info("analyze: one series per ligand (--analyze-ligand each): %s. "
                 "The first one keeps the names of a single-ligand run; the "
                 "others carry their resname.", ", ".join(cfg.analytes))
    elif chosen and cfg.analytes != [cfg.topo.lig_resname]:
        LOG.info("analyze: the analyte of contacts, hydrogen bonds, reactive "
                 "distance and MM/GBSA is %s (--analyze-ligand).",
                 cfg.analytes[0])


def _check_the_analyte_was_chosen(cfg: AnaCfg, a) -> None:
    """F420: with more than one ligand in the site, molechestra does not pick the
    one it measures.

    Until 2026-11-26 `contacts`, `hbonds`, the reactive distance and the
    MM/GBSA silently used the MAIN ligand, so a number of the set was read as
    a number of the molecule. There is nothing to deduce here -both molecules
    are ligands of the same pocket-, so it stops and says what to pass.

    An analysis whose residues are already named is not ambiguous:
    `--reactive-pair` writes the masks, and `--mmgbsa-extra-ligand ligand`
    declares the analyte to be the whole set."""
    measured = cfg.topo.included_ligands
    if len(measured) < 2 or getattr(a, "analyze_ligand", None):
        return
    ambiguous = [x for x in cfg.analyses if x in SINGLE_LIGAND_ANALYSES]
    if cfg.explicit_pairs and "dist" in ambiguous:
        ambiguous.remove("dist")
    if cfg.mmgbsa_extra_ligand == "ligand" and "mmgbsa" in ambiguous:
        ambiguous.remove("mmgbsa")
    if not ambiguous:
        return
    raise PreflightError(
        "[analyze] this system has more than one ligand in the site ("
        + ", ".join(measured) + ") and "
        + ", ".join(ambiguous)
        + " measure ONE molecule: molechestra does not choose which one.\n"
        "  Say it with one of these:\n"
        f"    --analyze-ligand {measured[0]}   (that molecule is the analyte; "
        "the others stay in the system and keep their own RMSD and "
        "clustering)\n"
        "    --analyze-ligand each    (each ligand on its own: one series of "
        "contacts, hydrogen bonds, reactive distance and MM/GBSA per "
        "ligand)\n"
        f"    --exclude-ligand {measured[1]}   (leave that one out of what is "
        "measured; it stays in the prmtop and in the MD)\n"
        "  Or ask only for the analyses that already give one series per "
        "ligand: --analyses rmsd,rmsf,pca,cluster.")


def _native_contacts(cfg: AnaCfg, a) -> None:
    """--nc-groups 'A[/B]' -> cfg.nc_groups, and the cut-off parameters.

    One group: native contacts WITHIN it (e.g. the folding of a domain). Two
    groups: the contacts BETWEEN them (an interface, a loop against the rest).
    Giving the groups without asking for the analysis adds it: nobody writes the
    groups in order not to use them."""
    spec = getattr(a, "nc_groups", None)
    if not spec:
        if "natcontacts" in cfg.analyses:
            raise PreflightError(
                "[analyze] natcontacts needs the residues: --nc-groups '1-76' "
                "(contacts within the group) or --nc-groups '1-10/60-76' "
                "(between the two groups). Residue numbers of the prmtop.")
        return
    parts = str(spec).split("/")
    if len(parts) > 2:
        raise PreflightError(
            f"--nc-groups '{spec}': one or two groups separated by '/' are "
            "accepted, e.g. '1-10/60-76'.")
    groups = []
    for k, part in enumerate(parts, 1):
        g = parse_residue_list(part, "--nc-groups")
        if not g:
            raise PreflightError(
                f"--nc-groups '{spec}': group {k} ended up empty.")
        groups.append(g)
    nres = len(cfg.topo.resnames)
    solvent_res = set(cfg.topo.solvent)
    for g in groups:
        outside = [r for r in g if r < 1 or r > nres]
        if outside:
            raise PreflightError(
                f"--nc-groups: residue {outside[0]} does not exist (the prmtop "
                f"has {nres}).")
        water = [r for r in g if r in solvent_res]
        if water:
            raise PreflightError(
                f"--nc-groups: residue {water[0]} "
                f"({cfg.topo.resnames[water[0] - 1]}) is solvent or a box ion, "
                "which is stripped before analysing.")
    if len(groups) == 2:
        shared = sorted(set(groups[0]) & set(groups[1]))
        if shared:
            raise PreflightError(
                f"--nc-groups '{spec}': the groups overlap (residue "
                f"{shared[0]}). For the internal contacts of a group, pass only "
                "one.")
    dist = getattr(a, "nc_distance", None)
    if dist is None:
        raise PreflightError(
            "[analyze] natcontacts needs the contact cut-off explicitly: "
            "--nc-distance <A> (between heavy atoms), with the source that "
            "matches your question.\n"
            f"  molechestra does not set one: the cpptraj one "
            f"({NC_DISTANCE_CPPTRAJ} A) with heavy atoms mostly counts trivial "
            "contacts and Q stays near 1 even when the structure changes.")
    if dist <= 0:
        raise PreflightError(
            f"--nc-distance {dist}: the cut-off has to be positive (A).")
    cfg.nc_distance = float(dist)
    off = getattr(a, "nc_resoffset", None)
    if off is not None:
        if off < 0:
            raise PreflightError(
                f"--nc-resoffset {off}: it has to be >= 0.")
        cfg.nc_resoffset = int(off)
    cfg.nc_groups = groups
    if len(groups) == 1 and cfg.nc_resoffset is None:
        LOG.warning(
            "analyze: natcontacts with a single group and without "
            "--nc-resoffset: the contacts between sequence neighbours "
            "(i, i+1...) are counted, which are almost never lost and push Q "
            "towards 1. For a folding Q they are excluded with "
            "--nc-resoffset.")
    if "natcontacts" not in cfg.analyses:
        LOG.info("analyze: --nc-groups given: 'natcontacts' is added.")
        cfg.analyses = [x for x in ANALYSES + EXTRA
                        if x in cfg.analyses or x == "natcontacts"]


def _no_ligand_site_and_cutoff(cfg: AnaCfg, a) -> None:
    """F168 (review of F167): without a ligand,
    - the local RMSD is "the ligand inside the site": with --site-residues the
      report and 'methods' described it that way. It is ignored with a warning;
    - the default threshold of 'dist' (NAC_CUTOFF) is the one of the
      cofactor-substrate hydride transfer: for another pair it has no source, so
      an explicit --nac-cutoff is required."""
    if cfg.site_residues:
        LOG.warning("analyze: system without a ligand: --site-residues is "
                    "ignored (the local RMSD measures the ligand inside its "
                    "site).")
        cfg.site_residues = []
    if "dist" in cfg.analyses and getattr(a, "nac_cutoff", None) is None:
        raise PreflightError(
            "[analyze] system without a ligand with --analyses dist: the "
            f"default threshold ({NAC_CUTOFF} A) is the NAC criterion of a "
            "cofactor-substrate pair and does not hold for another pair. Pass "
            "--nac-cutoff with the threshold that matches your pair (and its "
            "source).")


def _skip_without_ligand(cfg: AnaCfg, by_name: set[str]) -> None:
    """F167: without a ligand, whatever measures the ligand is not computed.
    Asked for by name it aborts (somebody wants it and is not going to get it);
    arrived through 'all' it is skipped with a warning and left in
    summary.json."""
    cfg.no_ligand = True
    reasons = {
        "contacts": "the contacts are those of the ligand with its environment",
        "mmgbsa": "MM/GBSA computes the binding of the ligand",
    }
    if not cfg.cluster_bb:
        reasons["cluster"] = ("the clustering is of the ligand (with "
                              "--cluster-backbone the backbone is clustered)")
    if not cfg.explicit_pairs:
        reasons["dist"] = ("the reactive distance is cofactor-ligand (a pair "
                           "without a ligand is asked for with "
                           "--reactive-pair)")
    if not cfg.topo.cofactor:
        reasons["hbonds"] = ("the H bonds are those of the ligand and of the "
                             "cofactor with the protein, and there is neither")
    asked = [x for x in cfg.analyses if x in reasons and x in by_name]
    if asked:
        raise PreflightError(
            "[analyze] the system was built without a ligand (--no-ligand) and "
            "you asked by name for analyses that need it:\n  - "
            + "\n  - ".join(f"{x}: {reasons[x]}" for x in asked))
    left_out = [x for x in cfg.analyses if x in reasons]
    if left_out:
        LOG.warning("analyze: system without a ligand (--no-ligand): %s is "
                    "skipped. It is recorded in summary.json.",
                    "; ".join(f"{x} ({reasons[x]})" for x in left_out))
    cfg.skipped = {x: reasons[x] for x in left_out}
    cfg.analyses = [x for x in cfg.analyses if x not in reasons]
    if not cfg.analyses:
        raise PreflightError("[analyze] without a ligand there is no analysis "
                             "left to do with what was asked for.")


def _apply_reaction(ctx: Ctx, cfg: AnaCfg, a, lig_resname, cof_resname
                      ) -> None:
    """--reaction: builds the reactive pair, the triplet and the angle from the
    reaction that 'separate' resolved (reaction.json). Anything already coming
    from the console wins; what is filled in is said in the log and stays in
    the SUMMARY."""
    from .. import reactions

    rj = ctx.paths.reaction_json
    if not rj.exists():
        return
    try:
        info = json.loads(rj.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    cfg.reaction = info
    names = _ligand_names(ctx, lig_resname)
    number = _prmtop_number(ctx)
    pairs, angles = [], []
    for c in info.get("criterios", []):
        m1 = reactions.mask(c["donante"], lig_resname=lig_resname,
                               cof_resname=cof_resname,
                               ligand_atom_names=names, prmtop_number=number)
        m2 = reactions.mask(c["aceptor"], lig_resname=lig_resname,
                               cof_resname=cof_resname,
                               ligand_atom_names=names, prmtop_number=number)
        if not (m1 and m2):
            LOG.warning("analyze: the criterion '%s' of --reaction %s could "
                        "not be translated into masks; it is skipped.",
                        c["nombre"], info.get("reaccion"))
            continue
        pairs.append(f"{m1}:{m2}")
        if c.get("angulo"):
            angles.append(tuple(c["angulo"]))
    if pairs and not cfg.explicit_pairs:
        cfg.explicit_pairs = parse_reactive_pairs(",".join(pairs), cfg.topo)
        LOG.info("analyze: --reaction %s -> reactive pair(s) %s",
                 info.get("reaccion"), "; ".join(pairs))
    if angles and not cfg.nac_angle:
        cfg.nac_angle = angles[0]
        if not cfg.triplets:
            LOG.info("analyze: --reaction %s defines an angle criterion "
                     "(%.0f-%.0f degrees) but the atom that is transferred "
                     "(%s) cannot be identified on its own in the prmtop. The "
                     "distance is measured; for the full NAC pass "
                     "--nac-triplet 'RES@A:RES@B:RES@C'.",
                     info.get("reaccion"), angles[0][0], angles[0][1],
                     info["criterios"][0].get("transferido") or "H")
            cfg.nac_angle = None


def _prmtop_number(ctx: Ctx):
    """(chain, resseq of the PDB) -> residue number in the prmtop.

    The prmtop numbers straight through in the order of complex.pdb (the same
    index that bonds.py uses for the tleap 'bond' lines). Without complex.pdb ->
    None, and the mask falls back to the resname (with a warning)."""
    from ..bonds import tleap_indices
    f = ctx.paths.complex_pdb
    if not f.exists():
        LOG.warning("analyze: without complex.pdb the catalytic residue cannot "
                    "be translated into its prmtop number: the mask goes by "
                    "name and covers ALL the copies of that residue.")
        return None
    table: dict[tuple, int] = {}
    for (ch, rs, ic, _rn), n in tleap_indices(f).items():
        if n > 0 and not ic:
            table.setdefault((ch, rs), n)

    def number(chain, resseq):
        return table.get((chain, int(resseq)))
    return number


def _ligand_names(ctx: Ctx, lig_resname: str) -> list | None:
    """Atom names of the ligand IN THE ORDER of the SMILES (which is that of the
    .mol2 'param' left behind): it is what translates a SMARTS index into a
    name."""
    from ..paramcache import _mol2_atom_names
    mol2 = ctx.paths.lig_mol2
    if mol2.exists():
        try:
            return _mol2_atom_names(mol2)
        except OSError:
            pass
    key = ctx.state.data.get("meta", {}).get("param_key")
    if key:
        from ..paramcache import ParamLibrary
        entry = ParamLibrary(getattr(ctx.args, "params_dir", None))             .find_ligand(key)
        if entry:
            return entry.meta.get("atom_names")
    return None


def _stage_arg(ctx: Ctx, stage: str, key: str):
    """An argument a stage ran with, according to state.json.

    F504: `state.py` records them with `str(value)`, so a REPEATABLE flag
    lands there as the text of the list (`'["FOL@C3"]'`) and not as a list.
    Reading it raw gave `'["FOL'` as a resname and `analyze` aborted on
    re-entry saying it was not a ligand of the set (measured on the 1RA2 run
    of 2026-12-06). Anything that was written as a list is handed back as a
    list; the scalars (--lig-reactive, --cof-reactive) are not touched.
    """
    import ast

    try:
        val = (ctx.state.data.get("stages", {}).get(stage, {})
               .get("args", {}).get(key))
    except AttributeError:                       # pragma: no cover - defensive
        return None
    if val in (None, "", "None"):
        return None
    if isinstance(val, str) and val.startswith("[") and val.endswith("]"):
        try:
            parsed = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return val
        if isinstance(parsed, (list, tuple)):
            return [x for x in parsed if x not in (None, "")] or None
    return val


#: name of a production chunk generated by --chunk-ns (md.001.nc, ...)
RE_CHUNK = re.compile(r"^md\.(\d+)\.nc$")


def _gamd_trajectories(ctx: Ctx) -> tuple[list[list[Path]], dict]:
    """--gamd: rep*/gamd.nc + rep*/gamd.log, and what is needed to separate the
    production (the cMD and the boost equilibration are NOT measured) and to
    pair each frame with its boost."""
    a, work = ctx.args, ctx.work
    trajs = sorted(work.glob("rep*/gamd.nc"), key=lambda p: _natural(str(p)))
    trajs = [t.resolve() for t in trajs if t.stat().st_size > 0]
    if not trajs:
        raise PreflightError(
            f"[analyze] --gamd: there is no rep*/gamd.nc in {work} (see "
            "GAMD_README.md to run it).")
    logs = []
    for t in trajs:
        log = t.parent / "gamd.log"
        if not log.exists():
            raise PreflightError(
                f"[analyze] --gamd: {log.relative_to(work)} is missing. "
                "Without the boost of each frame no reweighting is possible.")
        logs.append(log)
    gin = work / "gamd.in"
    text = gin.read_text() if gin.exists() else ""

    def field_value(name, default=None):
        m = re.search(rf"\b{name}\s*=\s*([0-9.]+)", text, re.IGNORECASE)
        return float(m.group(1)) if m else default

    info = (ctx.state.data.get("stages", {}).get("md-inputs", {})
            .get("extra", {}).get("gamd") or {})
    ntcmd = int(info.get("ntcmd") or field_value("ntcmd", 0))
    nteb = int(info.get("nteb") or field_value("nteb", 0))
    ntwx = int(field_value("ntwx", 0) or 0)
    if not ntwx:
        raise PreflightError("[analyze] --gamd: cannot find ntwx in gamd.in "
                             "(it is needed to pair frames and gamd.log).")
    temp = float(getattr(a, "gamd_temp", None) or field_value("temp0", 300.0))
    start = ntcmd + nteb
    first = start // ntwx + 1
    LOG.info("analyze[GaMD]: %d replica(s); production from step %d "
             "(frame %d: %d of cMD + %d of boost equilibration are discarded), "
             "T=%.1f K, ntwx=%d", len(trajs), start, first, ntcmd,
             nteb, temp, ntwx)
    return [[t] for t in trajs], {"temp": temp, "ntwx": ntwx,
                                  "prod_start_step": start,
                                  "first_frame": first, "logs": logs}


def _find_trajs(a, work: Path) -> list[list[Path]]:
    """Production trajectories, GROUPED BY REPLICA.

    Each element is the list of chunks of one replica. Normally it is just one
    (`rep1/md.nc`), but with `--chunk-ns` the production ends up split into
    `md.001.nc`, `md.002.nc`, ... and the chunks of one replica are ONE
    trajectory: they are loaded together, in order, with several `trajin`.

    With an explicit `--traj` the usual criterion is respected -one file, one
    replica- unless the names are molechestra chunks, in which case they are grouped
    by folder. The rule is that of the program itself, not a general
    heuristic."""
    given = getattr(a, "traj", None)
    if given:
        out = []
        for t in given:
            pt = Path(t)
            if not pt.is_absolute():
                pt = work / pt
            if not pt.exists():
                raise PreflightError(f"[analyze] --traj: {pt} does not exist")
            out.append(pt.resolve())
        if any(RE_CHUNK.match(p.name) for p in out):
            return _group(out)
        return [[p] for p in out]

    found = list(work.glob("rep*/md.nc")) + list(work.glob("rep*/md.*.nc"))
    empty = [p for p in found if p.stat().st_size == 0]
    for v in empty:
        LOG.warning("analyze: %s is empty; it is ignored.", v.relative_to(work))
    return _group([p.resolve() for p in found
                     if p.stat().st_size > 0])


def _group(paths: list[Path]) -> list[list[Path]]:
    """Groups by replica folder and sorts the chunks by their number.

    F481: a replica can span SEVERAL folders with the same name: the batch of
    a work dir (`a/rep1`) and a segment written by `molechestra continue --prmtop
    --rst -o seg` (`seg/rep1`), which numbers its chunks from 001 again.
    Sorting the whole group by number interleaved them (a/001, seg/001,
    a/002, ...) with no error. The chunks are sorted INSIDE each folder; the
    folders keep the order they were given in (the command line is the only
    thing that says which batch came first), it is logged, and whatever
    CONTINUE.json says about it is checked (`_check_junctions`).
    """
    groups: dict[str, list[Path]] = {}
    rank: dict[Path, int] = {}
    for p in paths:
        groups.setdefault(p.parent.name, []).append(p)
        rank.setdefault(p.parent, len(rank))
    out = []
    for rep in sorted(groups, key=_natural):
        members = groups[rep]
        folders = sorted({p.parent for p in members}, key=rank.__getitem__)
        if len(folders) > 1:
            _check_junctions(rep, folders, set(rank), members)
            LOG.warning(
                "analyze: %s is made of %d folders, concatenated in the order "
                "they were given: %s. That order IS the time axis: the old "
                "batch has to go first.", rep, len(folders),
                " -> ".join(str(f) for f in folders))
        out.append([p for f in folders
                    for p in sorted((m for m in members if m.parent == f),
                                    key=_chunk_order)])
    return out


def _check_junctions(rep: str, folders: list[Path], given: set[Path],
                     members: list[Path]) -> None:
    """Aborts if CONTINUE.json contradicts how the folders of `rep` are glued.

    A foreign segment records, per replica, the restart it started from
    (`replicas[].source`). If that restart lives in one of the folders passed
    to --traj, it has to be the folder right BEFORE the segment's in the
    same replica: anything else is the time axis reversed or a segment glued
    to another replica (its rep1 can continue the old rep2, if that --rst was
    given first). A source outside what was passed (a copy moved from another
    machine, a relative path of an old record) cannot be checked, and it
    says so.
    """
    resolved = {f.resolve(): f for f in given}
    for i, folder in enumerate(folders):
        for src in _segment_sources(folder):
            if not src.is_absolute():
                LOG.warning("analyze: the record of %s says it started from "
                            "%s, a relative path: the junction cannot be "
                            "checked.", folder, src)
                continue
            where = resolved.get(src.parent.resolve())
            if where is None:
                LOG.warning("analyze: %s started from %s, which is not among "
                            "the --traj given: the junction with the previous "
                            "folder cannot be checked.", folder, src)
                continue
            before = folders[i - 1] if i > 0 else None
            if where != before:
                raise PreflightError(
                    f"[analyze] --traj: {folder} continues {src} (says "
                    f"{folder.parent}/continue_*/CONTINUE.json), but it was "
                    f"given "
                    + (f"right after {before}" if before is not None
                       else "FIRST in its replica")
                    + ".\n"
                    + (f"  {where} is another replica ({where.name}): "
                       "joining folders by name would glue the segment to "
                       f"the wrong one. Analyse {folder} with {where}, or "
                       "separately.\n" if where.name != rep else
                       f"  Pass {where} BEFORE {folder}: the order of --traj "
                       "is the time axis.\n"))
            _check_last_chunk(folder, src, before, members)


#: md.NNN.rst is the end of md.NNN.nc, and md.rst that of md.nc (number 0):
#: the naming of run_replicas.sh and continue.sh.
_RE_CHUNK_RST = re.compile(r"^md\.(?:(\d+)\.)?rst$")


def _chunk_number(p: Path) -> int | None:
    """0 for md.nc, NNN for md.NNN.nc, None for any other name."""
    if p.name == "md.nc":
        return 0
    m = RE_CHUNK.match(p.name)
    return int(m.group(1)) if m else None


def _check_last_chunk(folder: Path, src: Path, before: Path,
                      members: list[Path]) -> None:
    """The segment has to be glued right after the chunk it started from.

    Revision of F481: with the folders in the right order, a segment started
    from md.004.rst of a batch that went on to md.006.nc would get 005 and
    006 (another branch) in between, and the time axis would jump back.
    """
    m = _RE_CHUNK_RST.match(src.name)
    if not m:
        LOG.warning("analyze: %s started from %s, whose name does not say "
                    "which chunk of %s it ends: that it is the LAST one given "
                    "cannot be checked.", folder, src.name, before)
        return
    start = int(m.group(1)) if m.group(1) else 0
    later = sorted(p.name for p in members if p.parent == before
                   and (_chunk_number(p) or 0) > start)
    if later:
        raise PreflightError(
            f"[analyze] --traj: {folder} continues {src.name} of {before}, "
            f"and {', '.join(later)} of that folder were given as well. Those "
            "come AFTER the restart the segment started from: they are "
            "another branch, and glued in between the time axis would jump "
            "back.\n"
            f"  Pass {before} only up to the chunk that wrote {src.name}.")


def _segment_sources(folder: Path) -> list[Path]:
    """Restarts a foreign segment says `folder` started from."""
    out = []
    for rec in sorted(folder.parent.glob("continue_*/CONTINUE.json")):
        try:
            info = json.loads(rec.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            LOG.warning("analyze: %s cannot be read; the junctions of %s are "
                        "not checked.", rec, folder)
            continue
        if info.get("mode") != "foreign":
            continue
        for r in info.get("replicas") or []:
            if r.get("rep") == folder.name and r.get("source"):
                out.append(Path(r["source"]))
    return out


def _chunk_order(p: Path):
    """Order inside one replica: `md.nc` FIRST, then md.001.nc, md.002.nc...

    F472: it used to be `_natural(p.name)`, which puts `md.nc` -> ['md.nc']
    AFTER `md.001.nc` -> ['md.', 1, '.nc'], the opposite of what the comment
    next to it said. The two only live together when a production WITHOUT
    chunks is extended with `molechestra continue`: the first batch is md.nc and
    the segment is md.001.nc. Loaded in the wrong order cpptraj concatenates
    the second batch before the first and the time axis of the RMSD, of the
    PCA and of every series comes out scrambled, with no error anywhere.
    """
    m = RE_CHUNK.match(p.name)
    return (1, int(m.group(1)), "") if m else (0, 0, p.name)


def _natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _pick_reference(a, work: Path) -> Path | None:
    """Reference structure of the RMSD.

    Default: mini3.rst, the last minimisation = the starting point of the
    dynamics. It is what it makes sense to measure how much the system moved
    against (not against the crystal, which is not relaxed yet, nor against the
    first production frame, which already comes from heat+eq). Alternatives:
    --ref first (first frame of the trajectory) or --ref <file>."""
    spec = getattr(a, "ref", None)
    if spec in ("first", "primero"):
        return None                     # 'rms first' in cpptraj
    if spec:
        p = Path(spec)
        if not p.is_absolute():
            p = work / p
        if not p.exists():
            raise PreflightError(f"[analyze] --ref: {p} does not exist")
        return p.resolve()
    for name in ("mini3.rst", "mini2.rst", "mini1.rst"):
        cand = work / name
        if cand.exists():
            return cand.resolve()
    inpcrd = sorted(work.glob("*.inpcrd"))
    if inpcrd:
        LOG.info("analyze: there is no mini*.rst; using %s as the reference.",
                 inpcrd[0].name)
        return inpcrd[0].resolve()
    LOG.warning("analyze: no reference structure; the RMSD is measured against "
                "the FIRST FRAME of each replica ('rms first').")
    return None


def _pick_cpptraj() -> str:
    """Prefers the OpenMP build: stripping trajectories of tens of GB is what
    dominates the time and it scales with the cores."""
    for b in ("cpptraj.OMP", "cpptraj"):
        if which(b):
            return b
    raise PreflightError(
        "[analyze] cpptraj is not on the PATH.\n"
        "  It comes with AmberTools: activate the env ('conda activate "
        "molechestra') or pass the binary with --cpptraj.\n"
        "  'molechestra doctor' tells you what is missing.")
