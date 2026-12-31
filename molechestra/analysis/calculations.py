"""analysis/calculations.py

The analyses themselves. Each function writes its .in, runs it and leaves the
.dat files in analysis/data/. Those that go per replica run one cpptraj PER
REPLICA on purpose: if one replica goes wrong, the others are analysed anyway.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..errors import StageError
from . import clustering as _cluster
from . import cpptraj as _cp
from .constants import LIG_CONTACT_DISTANCE, PCA_VECS
from .cpptraj import (
    AVG_SET,
    XTAL_TAG,
    _header,
    _ref_tag,
    _rel,
    _rmsd_ref_tag,
    _trajin_all,
)
from .topology import _mask, _sanitise

if TYPE_CHECKING:  # only for the type annotations
    from .config import AnaCfg

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Naming: ONE ligand of the set at a time (F420-F422)                          #
# --------------------------------------------------------------------------- #
def _warn_environment(cfg) -> None:
    """What the environment of the contacts and of the hydrogen bonds does
    NOT include when the site holds more than one ligand.

    It is protein + cofactor, as it always was, so the definition does not
    move. The consequence has to be said: a contact or an occupancy can drop
    because the OTHER ligand is in the way, not because the pose changed, and
    nothing in these numbers would show it."""
    if len(cfg.topo.ligand_resnames) < 2:
        return
    LOG.info(
        "analyze: the environment of the contacts and of the hydrogen bonds "
        "is protein + cofactor, as in a single-ligand run: the contacts "
        "BETWEEN the ligands of the set (%s) are NOT in these numbers. A drop "
        "can be occlusion by the other ligand and not a change of pose; the "
        "contact between two of them is asked for by naming the atoms "
        "(--reactive-pair, --nac-triplet).",
        ", ".join(cfg.topo.ligand_resnames))


def _ligand_series(topo) -> list[tuple[str, int, str]]:
    """(resname, residue, suffix) for every COPY of every ligand of the set.

    EVERY ligand, including one left out with `--exclude-ligand`: that one is
    not the analyte and does not define the site, but it is still in the
    system (and in the receptor of the MM/GBSA), so its RMSD and its
    clustering are what say whether it stayed where it was put.

    With several copies of one ligand (--n-lig-copies) the copy number is
    appended, as it always was."""
    out: list[tuple[str, int, str]] = []
    for rn in topo.ligand_resnames:
        nums = topo.residues_of_ligand(rn)
        tag = topo.series_tag(rn)
        for k, res in enumerate(nums, 1):
            out.append((rn, res, tag + (f"_{k}" if len(nums) > 1 else "")))
    return out


# --------------------------------------------------------------------------- #
# rmsd                                                                         #
# --------------------------------------------------------------------------- #
def _ana_rmsd(cfg: AnaCfg) -> None:
    """RMSD of the receptor, of the ligand, of the cofactor and of the complex
    + Rg.

    Two different frames, and the difference matters:
      * the RECEPTOR and the COMPLEX are measured WITH fitting: how much the
        shape changed, leaving out the global rotation/translation.
      * the LIGAND and the COFACTOR are measured WITHOUT fitting (nofit) AFTER
        having aligned the protein: that measures whether they move inside the
        active site, which is the real question. An 'rms' with fitting on the
        ligand alone would only say how much the molecule deforms, which is not
        of interest.
    """
    t = cfg.topo
    m = cfg.masks
    ref = _rmsd_ref_tag(cfg)
    for i in range(1, cfg.n_reps + 1):
        d = f"{_rel(cfg.data, cfg.work)}/rep{i}"
        s = _header(cfg, extra_ref=True)
        s += f"trajin {_rel(cfg.strip_traj(i), cfg.work)}\n\n"
        s += _average_pass(cfg)
        s += "# --- global fit on the backbone of the protein ---\n"
        s += (f"rms bb {ref} {t.mask_protein}{m.fit}{m.mass} "
              f"out {d}_rmsd_bb.dat\n")
        # F994: the same series against an EXTERNAL structure (a crystal),
        # which has its own topology and its own numbering, so it carries its
        # own <refmask>
        if cfg.extra_ref is not None:
            # `nomod` is NOT decoration (F998): `rms` without it rotates and
            # translates the frame, and every `nofit` series below would then
            # be measured in the frame of the crystal instead of the one the
            # fit above left. MEASURED on CPPTRAJ V7.6.2: with this line
            # fitting, `complejo` goes from 0.4148 to 0.4152 A on a system
            # whose external reference is the system itself, and from 0 to
            # 32.29 A when the reference is rotated 90 degrees. `nomod`
            # ("calculate the best-fit RMSD without modifying the
            # coordinates", `cpptraj help rms`) makes it order-independent.
            s += (f"rms bb_xtal ref {XTAL_TAG} {t.mask_protein}{m.fit} "
                  f"{cfg.extra_ref_mask or (t.mask_protein + m.fit)}"
                  f"{m.mass} nomod out {d}_rmsd_bb.dat\n")
        # per chain, if there is more than one (a dimer moves differently in
        # each chain)
        if len(t.chains) > 1:
            for k, (start, end) in enumerate(t.chains, 1):
                s += (f"rms bb_seg{k} {ref} :{start}-{end}{m.fit} "
                      f"nofit out {d}_rmsd_bb.dat\n")
        s += "\n# --- the whole solute (heavy atoms) = 'complex' ---\n"
        s += (f"rms complejo {ref} {t.mask_solute}{m.rmsd_atoms} nofit "
              f"out {d}_rmsd_complex.dat\n")
        s += ("\n# --- ligand and cofactor IN the frame of the protein "
              "(nofit) ---\n")
        # --extra-ligand (F325): each ligand of the set gets its OWN series.
        # They were placed in the same docked pose, but in MD each one moves on
        # its own and one of them can leave while the other stays: mixing them
        # would hide exactly that. A ligand left out with --exclude-ligand
        # KEEPS its series on purpose (review of 2026-11-26): it is still in
        # the system and in the receptor of the MM/GBSA, and this is what
        # says whether it stayed where it was put.
        for _rn, res, suffix in _ligand_series(t):
            s += (f"rms ligando{suffix} {ref} :{res}{m.rmsd_atoms} nofit "
                  f"out {d}_rmsd_lig.dat\n")
        for k, res in enumerate(t.cofactor, 1):
            suffix = f"_{k}" if len(t.cofactor) > 1 else ""
            s += (f"rms cofactor{suffix} {ref} :{res}{m.rmsd_atoms} nofit "
                  f"out {d}_rmsd_lig.dat\n")
        s += "\n# --- compactness of the protein ---\n"
        # `radgyr mass` is not a fit and does not follow --no-fit-mass: the
        # radius of gyration IS defined with the masses (sum m_i r_i^2 / M).
        s += f"radgyr rog {t.mask_protein} mass out {d}_radgyr.dat\n"
        if cfg.site_residues:
            site = _mask(cfg.site_residues)
            s += (
                "\n# --- LOCAL frame: fit on the BINDING SITE ---\n"
                "# The global fit above mixes two things: how much the ligand\n"
                "# moved in the pocket and how much everything else moved (a\n"
                "# distant loop, a domain that rotates). Re-fitting on the\n"
                "# residues of the site, the RMSD of the ligand measures ONLY\n"
                "# the first, which is the real question.\n"
                "# It goes at the end on purpose: 'rms' with fitting\n"
                "# reorients the frame, so everything 'nofit' above has to be\n"
                "# computed already.\n")
            s += (f"rms sitio {ref} {site}{m.fit}{m.mass} "
                  f"out {d}_rmsd_site.dat\n")
            for _rn, res, suffix in _ligand_series(t):
                s += (f"rms ligando_sitio{suffix} {ref} "
                      f":{res}{m.rmsd_atoms} nofit out {d}_rmsd_site.dat\n")
        s += "run\nquit\n"
        _cp._cpptraj(cfg, f"02_rmsd_rep{i}", s, tag=f"rmsd rep{i}")
        if cfg.extra_ref is not None:
            _check_extra_ref(cfg, Path(f"{cfg.data}/rep{i}_rmsd_bb.dat"),
                             rep=i)


def _check_extra_ref(cfg: AnaCfg, dat: Path, *, rep: int = 1) -> None:
    """Did the series against the external reference actually come out? (F997)

    MEASURED on CPPTRAJ V7.6.2: when the target mask and the reference mask
    select a DIFFERENT number of atoms (`:1-20@CA` with 14 against
    `:1-10@CA` with 7), cpptraj does not fail. It writes «Warning: Number of
    atoms in target mask (14) does not equal number of atoms in reference
    mask (7)» + «Setup incomplete for [rms]: Skipping», leaves the column out
    of the data file and **returns 0**. Without this check, `--extra-ref`
    with a mask that does not match would go by in silence and the report
    would simply not have the series.
    """
    try:
        head = dat.read_text(encoding="utf-8", errors="replace").split(
            "\n", 1)[0]
    except OSError:
        head = ""
    if "bb_xtal" in head:
        return
    raise StageError(
        f"--extra-ref {cfg.extra_ref}: cpptraj did not compute the RMSD "
        f"against that structure and it does NOT fail when it cannot "
        f"(it returns 0 and leaves the column out). The usual reason is "
        f"that the mask selects a different number of atoms in the "
        f"system and in the reference: give the one of the reference "
        f"with --extra-ref-mask (in ITS numbering). The log says how "
        f"many atoms each one selected: "
        f"{_rel(cfg.scripts, cfg.work)}/02_rmsd_rep{rep}.log")


def _average_pass(cfg: AnaCfg) -> str:
    """`--rmsd-ref average`: the first of the two passes (F994).

    cpptraj has no `average` reference keyword. The documented way of fitting
    to the average structure is to build it first and name it afterwards
    (cpptraj.lyx, section `average`: "To create an average structure of atoms
    named CA and then use it as a reference for an rms command in a
    subsequent run"), with a `run` in between because the action does not
    produce the set until the pass is over. The global motion is removed
    before averaging, which the same section asks for: "typically one will
    want to remove global rotational and translation movement prior to this
    command by using e.g. the rms command".

    The average is that of the replica the script is about: each one gets its
    own, because each .in reads one replica.
    """
    if getattr(cfg, "rmsd_ref", "start") != "average":
        return ""
    t, m = cfg.topo, cfg.masks
    return ("# --- pass 1: the AVERAGE structure of this replica, which is\n"
            "# what the RMSD below is measured against (--rmsd-ref average)\n"
            f"rms toavg_fit first {t.mask_protein}{m.fit}{m.mass}\n"
            f"average crdset {AVG_SET}\n"
            "run\n\n")


# --------------------------------------------------------------------------- #
# rmsf                                                                         #
# --------------------------------------------------------------------------- #
def _ana_rmsf(cfg: AnaCfg) -> None:
    """Per-residue RMSF with respect to the AVERAGE structure (not to the
    reference).

    It has to be against the average: the RMSF is a fluctuation, and measuring
    it against an external structure would mix the systematic displacement with
    the fluctuation. Hence the two passes (compute the average, then align
    against the average), which is the cpptraj idiom for this."""
    t = cfg.topo
    m = cfg.masks
    for i in range(1, cfg.n_reps + 1):
        d = f"{_rel(cfg.data, cfg.work)}/rep{i}"
        s = _header(cfg, with_ref=False)
        s += f"trajin {_rel(cfg.strip_traj(i), cfg.work)}\n\n"
        s += "# pass 1: average structure\n"
        # F995: these two fits carry `mass` like every other fit of `analyze`.
        # They did not until F995, with no criterion written anywhere.
        s += f"rms first {t.mask_protein}{m.fit}{m.mass}\n"
        s += "average crdset PROMEDIO\n"
        s += "run\n\n"
        s += "# pass 2: fluctuation with respect to the average\n"
        s += f"rms toavg ref PROMEDIO {t.mask_protein}{m.fit}{m.mass}\n"
        s += (f"atomicfluct out {d}_rmsf.dat {t.mask_protein}{m.rmsf} "
              "byres\n")
        s += "run\nquit\n"
        _cp._cpptraj(cfg, f"03_rmsf_rep{i}", s, tag=f"rmsf rep{i}")


# --------------------------------------------------------------------------- #
# pca                                                                          #
# --------------------------------------------------------------------------- #
def _ana_pca(cfg: AnaCfg) -> None:
    """Cartesian PCA on the CA of the protein, with ALL the replicas together.

    Together on purpose: the point of the PCA is to see whether the replicas
    explore the same conformational subspace or each one stays in its own mode
    (which is what was seen in 5G6R). Projected into a common space they can be
    compared; separately they cannot.

    The cpptraj order is mandatory: align -> covariance matrix -> diagonalise ->
    project, and the last three are 'analysis' (they go after 'run', with
    runanalysis)."""
    t = cfg.topo
    m = cfg.masks
    d = _rel(cfg.data, cfg.work)
    mask = f"{t.mask_protein}{m.pca}"
    s = _header(cfg)
    s += _trajin_all(cfg)
    s += "\n# align on the backbone and keep the coordinates in memory\n"
    s += f"rms fit {_ref_tag(cfg)} {t.mask_protein}{m.fit}{m.mass}\n"
    s += "createcrd CRD\n"
    s += "run\n\n"
    s += "# cartesian covariance matrix of the CA\n"
    s += f"crdaction CRD matrix covar name COVAR {mask}\n"
    # nmwizmask is MANDATORY here: without it, 'nmwiz' uses the loaded topology
    # (the whole stripped system) and aborts with "nmwiz topology size N does
    # not match eigenvector size M", because the PCA is on a subset of atoms.
    # With the mask it writes a .nmd with only those atoms, which is what
    # VMD/NMWiz needs to animate the modes.
    s += (f"runanalysis diagmatrix COVAR out {d}/pca_eigenvalues.dat "
          f"vecs {max(cfg.pca_modes, PCA_VECS)} name MODOS "
          f"nmwiz nmwizvecs {cfg.pca_modes} nmwizmask {mask} "
          f"nmwizfile {d}/pca_modes.nmd\n")
    s += "\n# project the trajectory onto the first modes\n"
    s += (f"crdaction CRD projection PROY modes MODOS {mask} "
          f"beg 1 end {cfg.pca_modes} out {d}/pca_projection.dat\n")
    # The PC1-PC2 landscape is NOT done with the cpptraj 'hist' action. It was
    # tried: without an explicit min/max it picks a range that does not cover
    # the projections and silently DISCARDS most of the points (measured: the
    # sum of populations came out 0.008 instead of 1.0, that is, it lost 99 % of
    # the frames), warning only with a "Coordinates out of bounds" lost in the
    # log. And giving it a correct min/max would mean reading the projections
    # first, that is, a second pass. The histogram is computed on
    # pca_projection.dat, which holds the raw projections and is exact.
    s += ("\n# TOTAL VARIANCE so that the % each mode explains can be given.\n"
          "# 'diagmatrix vecs N' only returns N of the 3*Natom eigenvalues, so\n"
          "# their sum is NOT the total variance and normalising by it would\n"
          "# inflate the percentages. The trace of the covariance matrix (= sum\n"
          "# of ALL the eigenvalues) is the sum of the squared RMSF over the\n"
          "# same atoms and with the same fitting; verified numerically.\n")
    s += f"crdaction CRD atomicfluct out {d}/pca_variance.dat {mask} byatom\n"
    s += "runanalysis\nquit\n"
    _cp._cpptraj(cfg, "04_pca", s, tag="pca")


# --------------------------------------------------------------------------- #
# cluster                                                                      #
# --------------------------------------------------------------------------- #
def _ana_cluster(cfg: AnaCfg) -> None:
    """Clustering of the LIGAND without fitting = binding modes.

    'nofit' is the key: after aligning the protein, clustering the coordinates
    of the ligand WITHOUT fitting them again groups by WHERE it is in the
    pocket, which is what is wanted. With fitting it would group by the internal
    conformation of the ligand, which for a rigid ligand says nothing.

    sieve N: clusters with 1 of every N frames and then assigns the rest.
    Without this, a distance matrix of 30,000 frames does not fit in memory.

    WHICH algorithm runs and with what parameters is `cfg.cluster`
    (analysis/clustering.py, F940): by default the `hieragglo averagelinkage`
    of always, and from the console any of the four cpptraj documents. This
    function only decides WHAT is clustered (each ligand of the set, and the
    backbone if it was asked for) and WHERE the files go."""
    t = cfg.topo
    cl = cfg.cluster
    d = _rel(cfg.data, cfg.work)
    _cluster.announce(cl, n_ligands=len(t.ligand_resnames))
    s = _header(cfg)
    s += _trajin_all(cfg)
    s += "\n# common frame: the protein aligned in every replica\n"
    s += (f"rms fit {_ref_tag(cfg)} {t.mask_protein}{cfg.masks.fit}"
          f"{cfg.masks.mass}\n")
    s += "createcrd CRD\n"
    s += "run\n\n"
    # --extra-ligand (F325): the binding modes of the OTHER ligands of the set
    # are their own question (one can stay in the pocket and the other leave).
    # EVERY ligand, including an --exclude-ligand one: see `_ligand_series`.
    # Without a ligand (F167) only the backbone clustering is left.
    for n, rn in enumerate(t.ligand_resnames):
        tag = t.series_tag(rn)
        reps_lig = cfg.outdir / f"clusters_lig{tag}"
        reps_lig.mkdir(parents=True, exist_ok=True)
        # F945: the comment says what the command actually measures. With a
        # metric that does not honour `nofit` (dme, qrmsd) this is NOT a
        # binding-mode clustering, whatever was asked for.
        s += (("\n" if n else "")
              + (f"# binding modes of the ligand {rn} (nofit: what matters "
                 "is the position in the site)"
                 if cl.measures_position(target="ligand")
                 else f"# clustering of the ligand {rn} by its internal "
                      f"conformation ({cl.fit_description(target='ligand')})")
              + "\n")
        s += _cluster.command(
            cl, name=f"CLIG{tag.lstrip('_')}",
            mask=_cluster.ligand_mask(cl, t, rn), target="ligand",
            prefix=f"{d}/clust_lig{tag}",
            repout=f"{_rel(reps_lig, cfg.work)}/lig",
            repdir=_rel(reps_lig, cfg.work))
    if cfg.cluster_bb:
        reps_bb = cfg.outdir / "clusters_bb"
        reps_bb.mkdir(parents=True, exist_ok=True)
        s += "\n# conformational states of the protein\n"
        s += _cluster.command(
            cl, name="CBB", mask=_cluster.backbone_mask(cl, t),
            target="backbone", prefix=f"{d}/clust_bb",
            repout=f"{_rel(reps_bb, cfg.work)}/bb",
            repdir=_rel(reps_bb, cfg.work))
    s += "runanalysis\nquit\n"
    _cp._cpptraj(cfg, "05_cluster", s, tag="cluster")


# --------------------------------------------------------------------------- #
# dist (reactive distance)                                                     #
# --------------------------------------------------------------------------- #
def _ana_dist(cfg: AnaCfg) -> None:
    """The REACTION COORDINATE: distance between the reactive atom of the
    cofactor and that of the ligand, for each copy of the cofactor.

    It is the metric that decides whether the MD says anything about the
    mechanism: a docked pose can be stable and at the same time have the
    reactive pair at 6 A, in which case it is not a productive geometry (what
    happened in 5G6R). The summary gives the mean and the % of time below
    --nac-cutoff."""
    pairs = _reactive_pairs(cfg)
    if not pairs:
        LOG.warning(
            "analyze: which the reactive atoms are is missing, so the reactive "
            "distance is NOT computed.\n"
            "  Pass them with --cof-reactive ATOM --lig-reactive ATOM "
            "(e.g. --cof-reactive C4N --lig-reactive C1 for NADPH, or N5/C7 "
            "for FAD),\n"
            "  or the pairs directly with --reactive-pair 'FAD@N5:LIG@C7'.")
        return

    LOG.info("analyze: reactive distance -> %s",
             "; ".join(f"{n} = {m1} ... {m2}" for n, m1, m2 in pairs))
    if cfg.triplets:
        # the triplet can be asked for without --nac-angle: there the angle is
        # measured and reported, but it does not enter the criterion (it stays
        # "distance only")
        criterion = (f"{cfg.nac_angle[0]:.0f}-{cfg.nac_angle[1]:.0f} degrees"
                     if cfg.nac_angle else "no threshold, only measured")
        LOG.info("analyze: NAC angle (%s) -> %s", criterion,
                 "; ".join(f"{n} = {a}-{b}-{c}"
                           for n, a, b, c in cfg.triplets))
    if cfg.faces:
        LOG.info("analyze: prochiral face -> %s",
                 "; ".join(f"{n} = dihedral {a}-{b}-{c}-{d_}"
                           for n, a, b, c, d_ in cfg.faces))
    for i in range(1, cfg.n_reps + 1):
        d = f"{_rel(cfg.data, cfg.work)}/rep{i}"
        s = _header(cfg, with_ref=False)
        s += f"trajin {_rel(cfg.strip_traj(i), cfg.work)}\n\n"
        for name, m1, m2 in pairs:
            s += f"distance {name} {m1} {m2} out {d}_dist.dat\n"
        # angle of the NAC criterion: the distance alone overestimates the
        # reactive population (a pair can be at 3.5 A with the hydride pointing
        # the other way)
        for name, m1, m2, m3 in cfg.triplets:
            s += f"angle a_{name} {m1} {m2} {m3} out {d}_angle.dat\n"
        # prochiral face: the SIGN of this dihedral says which side is attacked
        for name, m1, m2, m3, m4 in cfg.faces:
            s += f"dihedral f_{name} {m1} {m2} {m3} {m4} out {d}_face.dat\n"
        s += "run\nquit\n"
        _cp._cpptraj(cfg, f"06_dist_rep{i}", s, tag=f"dist rep{i}")


def _reactive_pairs(cfg: AnaCfg) -> list[tuple[str, str, str]]:
    """Atom pairs of the reaction coordinate -> [(name, mask1, mask2)].

    They are built from the reactive atoms (cofactor x ligand, all the copies),
    or taken as they come from --reactive-pair 'RES@ATOM:RES@ATOM'.

    With more than one analyte (--analyze-ligand each) there is one pair per
    ligand. The reactive atom of the MAIN ligand is --lig-reactive; that of
    any other ligand of the set is --extra-lig-reactive 'RESNAME@ATOM', the
    same flag `placepose` reads. Without it, that ligand has no reactive
    distance: molechestra does not guess which of its atoms reacts."""
    if cfg.explicit_pairs:
        return cfg.explicit_pairs

    t = cfg.topo
    if not cfg.analytes:
        return []
    if not cfg.cof_reactive:
        return []
    pairs = []
    missing = []
    for rn in cfg.analytes:
        atom = (cfg.lig_reactive
                if str(rn).upper() == str(t.lig_resname).upper()
                else cfg.extra_lig_reactive.get(str(rn).upper()))
        if not atom:
            if str(rn).upper() != str(t.lig_resname).upper():
                missing.append(rn)
            continue
        tag = t.series_tag(rn)
        lig_res = t.residues_of_ligand(rn)
        for ci, cres in enumerate(t.cofactor or [], 1):
            for li, lres in enumerate(lig_res, 1):
                suffix = ""
                if len(t.cofactor) > 1:
                    suffix += f"_cof{ci}"
                if len(lig_res) > 1:
                    suffix += f"_lig{li}"
                name = f"d_{cfg.cof_reactive}_{atom}{suffix}{tag}"
                pairs.append((_sanitise(name),
                              f":{cres}@{cfg.cof_reactive}",
                              f":{lres}@{atom}"))
    if missing:
        # asked for one series per ligand and one of them has no reactive
        # atom: that is a hole in what was asked for, not a detail
        say = LOG.warning if len(cfg.analytes) > 1 else LOG.info
        say("analyze: no reactive distance is measured for %s: its "
            "reactive atom was not declared. Pass it with "
            "--extra-lig-reactive '%s@ATOM' (the .lib name), or write "
            "the pair out with --reactive-pair.",
            ", ".join(missing), missing[0])
    if not t.cofactor:
        LOG.info("analyze: system without a cofactor: there is no "
                 "cofactor-ligand reactive pair to measure.")
    return pairs


# --------------------------------------------------------------------------- #
# hbonds                                                                       #
# --------------------------------------------------------------------------- #
def _ana_hbonds(cfg: AnaCfg) -> None:
    """Hydrogen bonds ligand<->protein and cofactor<->protein.

    The masks are restricted to nitrogen and oxygen (the real donors and
    acceptors): without that cpptraj evaluates every pair and the calculation
    runs out of time without giving anything new.

    They are selected BY ELEMENT (`@/N,O`) and not by name (F981). In cpptraj
    `@` selects by atom NAME, so `@N*,O*` meant "the atoms whose name starts
    with N or with O": for a protein that is the same set by accident, but the
    atom names of a ligand or of a cofactor are whatever whoever wrote its
    parameters chose (`--cofactor-prep`/`--cofactor-lib` take a file from
    outside), and the name mask left its donors and acceptors out WITHOUT
    warning -cpptraj only warns when a mask selects nothing, and the protein
    kept the mask full. Measured on tz2.ortho (cpptraj V7.6.2, 10 frames):
    with standard names both masks find the same 9 hydrogen bonds (4.778 per
    frame); renaming the N/O atoms of 6 of the 13 residues, `@N*,O*` finds
    ZERO and `@/N,O` still finds the same 9.

    What `@/` reads is the ELEMENT of the topology, which comes from
    `%FLAG ATOMIC_NUMBER`. tleap always writes it and the `parmwrite` of the
    stripped topology keeps it (checked), but `analyze --prmtop` accepts a
    topology from outside: in one without that block cpptraj assigns the
    element from the mass and the NAME, and there `@/N,O` degrades to what
    `@N*,O*` did.

    With more than one ligand in the site (--analyze-ligand each) there is ONE
    pair of sets per analyte. The environment stays what it always was -the
    protein plus the cofactor-: the other ligands of the set are NOT added to
    it, so the DEFINITION is the one of a single-ligand run. The VALUE is not
    comparable with one: the other ligand occupies part of the site, so an
    occupancy can drop because it is in the way and not because the pose
    moved.

    cpptraj's `hbond` is NOT run between two ligands of the set. If that
    contact is the question, name the atoms: --reactive-pair gives the
    distance and --nac-triplet the angle, which is a DECLARED geometric
    criterion, not an H-bond search."""
    t = cfg.topo
    prot = t.mask_protein
    _warn_environment(cfg)
    for i in range(1, cfg.n_reps + 1):
        d = f"{_rel(cfg.data, cfg.work)}/rep{i}"
        s = _header(cfg, with_ref=False)
        s += f"trajin {_rel(cfg.strip_traj(i), cfg.work)}\n\n"
        around = prot + (f",{t.mask_cofactor.lstrip(':')}"
                         if t.cofactor else "")
        # without a ligand (F167) cfg.analytes is empty and only the cofactor
        # block is left
        for rn in cfg.analytes:
            tag = t.series_tag(rn)
            mask = t.mask_of_ligand(rn)
            s += f"# ligand {rn} <-> protein (+ cofactor)\n"
            s += (f"hbond hb_lig_don{tag} donormask {mask}@/N,O "
                  f"acceptormask {around}@/N,O "
                  f"avgout {d}_hb_lig_don{tag}.dat\n")
            s += (f"hbond hb_lig_acc{tag} donormask {around}@/N,O "
                  f"acceptormask {mask}@/N,O "
                  f"avgout {d}_hb_lig_acc{tag}.dat\n")
        if t.cofactor:
            s += "\n# cofactor <-> protein\n"
            s += (f"hbond hb_cof_don donormask {t.mask_cofactor}@/N,O "
                  f"acceptormask {prot}@/N,O "
                  f"avgout {d}_hb_cof_don.dat\n")
            s += (f"hbond hb_cof_acc donormask {prot}@/N,O "
                  f"acceptormask {t.mask_cofactor}@/N,O "
                  f"avgout {d}_hb_cof_acc.dat\n")
        s += "run\nquit\n"
        _cp._cpptraj(cfg, f"07_hbonds_rep{i}", s, tag=f"hbonds rep{i}")


# --------------------------------------------------------------------------- #
# contacts                                                                     #
# --------------------------------------------------------------------------- #
def _ana_contacts(cfg: AnaCfg) -> None:
    """Residues in contact with the ligand (heavy atoms closer than the
    cut-off of `constants.LIG_CONTACT_DISTANCE`).

    It is what identifies the binding site without having assumed it: in 5G6R
    that is how it was seen that the site is at the interface of the dimer.

    One block per analyte (--analyze-ligand). The environment is the protein
    plus the cofactor, as it always was: the other ligands of the set are not
    added to it, so the DEFINITION is the one of a single-ligand run. The
    VALUE is not comparable with one: the other ligand occupies part of the
    site, so a contact can be lost to occlusion and not to a change of
    pose (`_warn_environment`)."""
    t = cfg.topo
    _warn_environment(cfg)
    around = t.mask_protein + (f",{t.mask_cofactor.lstrip(':')}"
                               if t.cofactor else "")
    for i in range(1, cfg.n_reps + 1):
        d = f"{_rel(cfg.data, cfg.work)}/rep{i}"
        s = _header(cfg, with_ref=False)
        s += f"trajin {_rel(cfg.strip_traj(i), cfg.work)}\n\n"
        atoms = cfg.masks.contact_atoms
        for rn in cfg.analytes:
            tag = t.series_tag(rn)
            s += (f"nativecontacts {t.mask_of_ligand(rn)}{atoms} "
                  f"{around}{atoms} "
                  f"byresidue distance {LIG_CONTACT_DISTANCE} \\\n"
                  f"  out {d}_contacts{tag}.dat "
                  f"resout {d}_contacts_res{tag}.dat\n")
        s += "run\nquit\n"
        _cp._cpptraj(cfg, f"08_contacts_rep{i}", s, tag=f"contacts rep{i}")


# --------------------------------------------------------------------------- #
# natcontacts                                                                  #
# --------------------------------------------------------------------------- #
def _ana_natcontacts(cfg: AnaCfg) -> None:
    """Native contacts within a group of residues or between two groups.

    'native' = present in the reference structure (mini3.rst by default, the
    starting point of the dynamics; with --ref first, the first frame of EACH
    replica, so the native set can change between replicas). Per frame cpptraj
    counts how many native ones are still there and how many new (non-native)
    contacts appeared. Q = native / N_native is computed in the summary, with N
    counted from the 'writecontacts' (one line per native contact).

    Heavy atoms, as in 'contacts'. 'byresidue' is needed for 'resoffset' to act
    and for the resout per residue pair."""
    g = cfg.nc_groups
    masks = " ".join(f"{_mask(x)}{cfg.masks.contact_atoms}" for x in g)
    ref = "ref [ini]" if cfg.ref is not None else "first"
    off = (f" resoffset {cfg.nc_resoffset}"
           if cfg.nc_resoffset is not None else "")
    for i in range(1, cfg.n_reps + 1):
        d = f"{_rel(cfg.data, cfg.work)}/rep{i}"
        s = _header(cfg)
        s += f"trajin {_rel(cfg.strip_traj(i), cfg.work)}\n\n"
        s += ("# native contacts: those of the reference; Q = native / "
              "N_native (N = lines of writecontacts)\n")
        s += (f"nativecontacts name natc {masks} byresidue "
              f"distance {cfg.nc_distance}{off} {ref} \\\n"
              f"  out {d}_natcont.dat writecontacts {d}_natcont_natives.dat "
              f"resout {d}_natcont_res.dat\n")
        s += "run\nquit\n"
        _cp._cpptraj(cfg, f"09_natcontacts_rep{i}", s,
                     tag=f"natcontacts rep{i}")
