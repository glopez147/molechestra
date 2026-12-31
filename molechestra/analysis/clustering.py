"""analysis/clustering.py

WHICH clustering cpptraj runs and with what (F940-F944).

Until this module existed `analyze` emitted one hard-wired line -`rms nofit
hieragglo clusters <N> averagelinkage sieve <N>`- and the console could only
change `<N>`. cpptraj documents four algorithms, four distance metrics and a
whole sieving / representative / cache machinery, and the choice between them
IS the scientific question: hierarchical agglomerative with a fixed count
always returns that many clusters, DBSCAN and DPeaks find how many there are
and label the rest as noise, and K-means is the cheap one for a big set.

ONE TABLE (`OPTIONS`) declares every option: its console flag, its cpptraj
keyword and which algorithms accept it. The validation ("that parameter
belongs to another method") and the rendering of the command both read that
table, so the console and what cpptraj gets cannot drift apart.

SOURCES. Every keyword and every default below comes from one of these; none
of it is invented:

  * `cpptraj help cluster` of CPPTRAJ V7.6.2, the binary AmberTools 26 ships
    (run on the conda env `ambertools26`). It is the authority on the exact
    spelling: the manual PDF breaks the underscores of `includesieved_cdist`
    and `cumulative_nosieve`.
  * Amber 2025 Reference Manual, section 37.12.5 `cluster`, pp. 852-860
    (algorithms on p. 853, metrics p. 855, sieving p. 856, best
    representative p. 856, K-dist hints p. 858, DPeaks p. 858).
  * Amber-MD/cpptraj `doc/cpptraj.lyx` (same text with the descriptions;
    checked identical in tag v7.00.0, which precedes the shipped V7.6.2).

WHAT IS DELIBERATELY NOT HERE, and why:

  * `nocluster`: it is in the master manual but NOT in `help cluster` of
    V7.6.2, the version that runs. Not confirmed on the binary, not emitted.
  * `readinfo` / `cnvtset` / `useframesincache`: they restart a clustering
    from a previous one. `analyze` builds its COORDS set from the stripped
    trajectories on every run, so there is nothing to restart from.
  * `data <dset>` / `euclid` / `manhattan` / `wgt`: clustering on DATA SETS
    instead of coordinates. This analysis clusters coordinates.
  * `pairdist` / `loadpairdist` / `savepairdist` / `pwrecalc`: reusing the
    pairwise matrix between runs. Only `pairwisecache` (where the matrix
    lives) is exposed, which is the one that decides whether the run fits in
    memory.
  * `clusterout` / `singlerepout`: a whole trajectory per cluster. `repout`
    (one PDB per representative) is what the report reads.
  * `summarysplit` / `splitframe` / `assignrefs` / `drawgraph`: no reader in
    `analyze` today.

WHAT THE METRIC DOES NOT LET YOU ASK (F945). Only `rms` and `srmsd` honour
`nofit`, and without `nofit` a clustering cannot answer WHERE the molecule is
in the pocket - which is the question the ligand clustering exists for.
Measured on V7.6.2: `qrmsd nofit` reports `best-fit` and warns about nothing,
and `dme` gives 0.000 between a frame and that same frame translated 8 A. So
either of them on a clustering that was asked for without fitting aborts.
For `srmsd` the symmetry correction is a search over the equivalent atoms for
every pair of frames, and cpptraj documents the `nofit` of its `symmrmsd`
ACTION as "not recommended" (cpptraj.lyx, `symmrmsd`); here it is deliberate
and it is what `analyze` has always done with `rms`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..errors import PreflightError
from .constants import HEAVY_ATOMS

LOG = logging.getLogger("molechestra")

#: Where every keyword and every default below comes from. It is DATA and not
#: only a comment on purpose: `methods` quotes it and the test of F940 reads
#: it, so a keyword added from memory has nowhere to hide.
SOURCES: tuple[str, ...] = (
    "`cpptraj help cluster` of CPPTRAJ V7.6.2, the binary AmberTools 26 "
    "ships (run on the conda env of the project)",
    "Amber 2025 Reference Manual, section 37.12.5 `cluster`, pp. 852-860",
    "Amber-MD/cpptraj `doc/cpptraj.lyx`, identical in tag v7.00.0 (which "
    "precedes the shipped V7.6.2) and in master V7.17.3",
)

#: the algorithms `cluster` accepts, in the order the manual lists them
#: (Amber25 p. 853). `hieragglo` is the one cpptraj itself falls back to.
ALGORITHMS: tuple[str, ...] = ("hieragglo", "kmeans", "dbscan", "dpeaks")

#: what molechestra has always run, and what it keeps running when nothing is
#: asked for (CLAUDE.md: the defaults do not change without an explicit
#: request). It is also cpptraj's own default (Amber25 p. 853, "hieragglo
#: (Default)").
DEFAULT_ALGORITHM = "hieragglo"

#: console name -> cpptraj keyword. cpptraj spells single-linkage just
#: `linkage` (Amber25 p. 853), which reads like "the linkage" and not like
#: "one of the three": the console name is explicit.
LINKAGES: dict[str, str] = {
    "single": "linkage",
    "average": "averagelinkage",
    "complete": "complete",
}

#: "Average-linkage (default)" (Amber25 p. 853), and what molechestra ran.
DEFAULT_LINKAGE = "average"

#: distance metrics. "(Default rms)" (Amber25 p. 855).
METRICS: tuple[str, ...] = ("rms", "srmsd", "dme", "qrmsd")
DEFAULT_METRIC = "rms"

#: metrics that document `nofit` / `mass`. `dme` is a distance-matrix RMSD,
#: so it is already invariant to rotation and translation and cpptraj gives it
#: neither; `qrmsd` is a BEST-FIT quaternion RMSD and gives only `mass`.
METRICS_WITH_NOFIT: tuple[str, ...] = ("rms", "srmsd")
METRICS_WITH_MASS: tuple[str, ...] = ("rms", "srmsd", "qrmsd")

#: how a sieved frame is put back into a cluster (Amber25 p. 856)
RESTORE: tuple[str, ...] = ("sievetoframe", "sievetocentroid",
                            "closestcentroid")

#: how the representative frame of a cluster is chosen (Amber25 p. 856)
BESTREP: tuple[str, ...] = ("cumulative", "centroid", "cumulative_nosieve")

#: where the pairwise distance matrix lives (Amber25 p. 855)
PAIRWISE_CACHE: tuple[str, ...] = ("mem", "disk", "none")

#: how DPeaks picks the cluster centres (Amber25 p. 854)
CHOOSEPOINTS: tuple[str, ...] = ("manual", "auto")

#: whether the coordinates are fitted before measuring the distance.
#: 'auto' = what `analyze` always did: the LIGAND without fitting (that
#: measures WHERE it sits in the pocket) and the BACKBONE with fitting.
FIT_MODES: tuple[str, ...] = ("auto", "fit", "nofit")

#: `clusters <n>` of a run that does not ask for anything else. It is the
#: value `analyze` has always used.
DEFAULT_CLUSTERS = 5

#: cluster 1 in every N frames and assign the rest afterwards. Without it the
#: pairwise matrix of a production run does not fit in memory.
DEFAULT_SIEVE = 10

#: seed of the RANDOM sieving. cpptraj uses the WALL-CLOCK TIME when
#: `sieveseed` is not given (Amber25 p. 856), which would make two runs of the
#: same analysis give different clusters. PROJECT.md §2 ("Reproducible: fixed
#: seeds") forbids that: the same 42 of ETKDG and of Vina is used, and it is
#: logged.
SIEVE_SEED = 42


# --------------------------------------------------------------------------- #
# The table                                                                    #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Opt:
    """One clustering option: console flag, cpptraj keyword, whose it is."""
    #: argparse dest
    dest: str
    #: the console flag
    flag: str
    #: the cpptraj keyword, or None when the option is not a keyword (a mask,
    #: a yes/no that selects another keyword)
    keyword: str | None
    #: which algorithms accept it. ALGORITHMS = every one of them.
    algorithms: tuple[str, ...]
    #: algorithms for which cpptraj makes it MANDATORY
    required_for: tuple[str, ...] = ()
    doc: str = ""


#: Every option, in one place. The validation and the rendering both read
#: this: a flag that is not here does not reach cpptraj, and a keyword that is
#: not here cannot be emitted.
OPTIONS: tuple[Opt, ...] = (
    Opt("cluster_algorithm", "--cluster-algorithm", None, ALGORITHMS,
        doc="which of the four cpptraj algorithms runs"),
    # ------------------------------------------------- per algorithm --------
    Opt("clusters", "--clusters", "clusters", ("hieragglo", "kmeans"),
        required_for=("kmeans",),
        doc="stop when <n> clusters remain (hieragglo) / number of clusters "
            "to build (kmeans)"),
    Opt("cluster_epsilon", "--cluster-epsilon", "epsilon",
        ("hieragglo", "dbscan", "dpeaks"), required_for=("dbscan", "dpeaks"),
        doc="hieragglo: stop when the minimum distance between clusters is "
            "greater than <e>; dbscan: distance cut-off between points; "
            "dpeaks: cut-off for the local density (A)"),
    Opt("cluster_linkage", "--cluster-linkage", None, ("hieragglo",),
        doc="which distance between two clusters is used: single, average "
            "(cpptraj's default) or complete"),
    Opt("cluster_epsilonplot", "--cluster-epsilonplot", "epsilonplot",
        ("hieragglo",),
        doc="write number of clusters vs epsilon, to choose the cut"),
    Opt("cluster_minpoints", "--cluster-minpoints", "minpoints", ("dbscan",),
        required_for=("dbscan",),
        doc="dbscan: minimum number of points that form a cluster"),
    Opt("cluster_kdist", "--cluster-kdist", "kdist", ("dbscan",),
        doc="dbscan: write the K-dist plot to choose minpoints/epsilon. "
            "cpptraj then does NOT cluster"),
    Opt("cluster_randompoint", "--cluster-randompoint", "randompoint",
        ("kmeans",),
        doc="kmeans: randomise the initial points (recommended by cpptraj)"),
    Opt("cluster_kseed", "--cluster-kseed", "kseed", ("kmeans",),
        doc="kmeans: seed of the random initial points"),
    Opt("cluster_maxit", "--cluster-maxit", "maxit", ("kmeans",),
        doc="kmeans: maximum number of iterations (cpptraj's default: 100)"),
    Opt("cluster_noise", "--cluster-noise", "noise", ("dpeaks",),
        doc="dpeaks: treat every point within epsilon of another cluster as "
            "noise"),
    Opt("cluster_choosepoints", "--cluster-choosepoints", "choosepoints",
        ("dpeaks",),
        doc="dpeaks: how the cluster centres are chosen. Without it only the "
            "decision graph is written and nothing is clustered"),
    Opt("cluster_distancecut", "--cluster-distancecut", "distancecut",
        ("dpeaks",),
        doc="dpeaks + choosepoints manual: minimum distance of a centre"),
    Opt("cluster_densitycut", "--cluster-densitycut", "densitycut",
        ("dpeaks",),
        doc="dpeaks + choosepoints manual: minimum density of a centre"),
    Opt("cluster_gauss", "--cluster-gauss", "gauss", ("dpeaks",),
        doc="dpeaks: density with Gaussian kernels instead of a discrete "
            "count"),
    # ------------------------------------------------------ the metric ------
    Opt("cluster_metric", "--cluster-metric", None, ALGORITHMS,
        doc="distance between two frames: rms, srmsd (symmetry-corrected), "
            "dme (distance matrix) or qrmsd (quaternion)"),
    Opt("cluster_mass", "--cluster-mass", "mass", ALGORITHMS,
        doc="mass-weight the RMSD"),
    Opt("cluster_fit", "--cluster-fit", None, ALGORITHMS,
        doc="whether the frames are fitted before measuring: auto (ligand "
            "without fitting, backbone with it), fit or nofit"),
    # ------------------------------------------------- the atoms ------------
    Opt("cluster_mask", "--cluster-mask", None, ALGORITHMS,
        doc="cpptraj mask of the LIGAND clustering, instead of the ligand's "
            "heavy atoms"),
    Opt("cluster_bb_mask", "--cluster-bb-mask", None, ALGORITHMS,
        doc="atoms of the backbone clustering: ca, backbone, heavy or a "
            "cpptraj mask"),
    Opt("cluster_include_h", "--cluster-include-h", None, ALGORITHMS,
        doc="cluster the ligand with its hydrogens as well (by default only "
            "the heavy atoms)"),
    # ------------------------------------------------------- sieving --------
    Opt("sieve", "--sieve", "sieve", ALGORITHMS,
        doc="cluster 1 in every N frames and assign the rest afterwards; "
            "0 = every frame"),
    Opt("cluster_sieve_random", "--cluster-sieve-random", "random",
        ALGORITHMS,
        doc="take the sieved frames at random instead of every Nth"),
    Opt("cluster_sieve_seed", "--cluster-sieve-seed", "sieveseed",
        ALGORITHMS,
        doc="seed of the random sieving (cpptraj's default is the wall-clock "
            "time, which is not reproducible)"),
    Opt("cluster_sieve_restore", "--cluster-sieve-restore", None, ALGORITHMS,
        doc="how a sieved frame is put back: sievetoframe, sievetocentroid "
            "or closestcentroid"),
    Opt("cluster_repsilon", "--cluster-repsilon", "repsilon", ALGORITHMS,
        doc="epsilon used to put the sieved frames back"),
    # -------------------------------------------- representative + cache ----
    Opt("cluster_bestrep", "--cluster-bestrep", "bestrep", ALGORITHMS,
        doc="how the representative frame is chosen: cumulative, centroid or "
            "cumulative_nosieve"),
    Opt("cluster_savenreps", "--cluster-savenreps", "savenreps", ALGORITHMS,
        doc="how many representatives per cluster are written (cpptraj's "
            "default: 1)"),
    Opt("cluster_pairwise_cache", "--cluster-pairwise-cache", "pairwisecache",
        ALGORITHMS,
        doc="where the pairwise matrix lives: mem (cpptraj's default), disk "
            "or none"),
    # ---------------------------------------------------- diagnostics -------
    Opt("cluster_silhouette", "--cluster-silhouette", "sil", ALGORITHMS,
        doc="silhouette per cluster and per frame: says whether the "
            "clustering is any good"),
    Opt("cluster_pop_vs_time", "--cluster-pop-vs-time", "cpopvtime",
        ALGORITHMS,
        doc="population of each cluster versus time"),
    Opt("cluster_avgout", "--cluster-avgout", "avgout", ALGORITHMS,
        doc="average structure of each cluster, in PDB"),
)

#: dest -> Opt, which is how the validation looks them up
BY_DEST: dict[str, Opt] = {o.dest: o for o in OPTIONS}


# --------------------------------------------------------------------------- #
# The resolved configuration                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class ClusterCfg:
    """What the `cluster` command of this run will say. Already validated."""
    algorithm: str = DEFAULT_ALGORITHM
    clusters: int = DEFAULT_CLUSTERS
    #: was `--clusters` typed? It decides whether the default count may be
    #: emitted next to an epsilon, and whether it is an error with dbscan.
    clusters_given: bool = False
    sieve: int = DEFAULT_SIEVE
    epsilon: float | None = None
    linkage: str | None = None
    epsilonplot: bool = False
    minpoints: int | None = None
    kdist: int | None = None
    randompoint: bool = False
    kseed: int | None = None
    maxit: int | None = None
    noise: bool = False
    choosepoints: str | None = None
    distancecut: float | None = None
    densitycut: float | None = None
    gauss: bool = False
    metric: str = DEFAULT_METRIC
    mass: bool = False
    fit: str = "auto"
    mask: str | None = None
    bb_mask: str | None = None
    include_h: bool = False
    sieve_random: bool = False
    sieve_seed: int | None = None
    sieve_restore: str | None = None
    repsilon: float | None = None
    bestrep: str | None = None
    savenreps: int | None = None
    pairwise_cache: str | None = None
    silhouette: bool = False
    pop_vs_time: bool = False
    avgout: bool = False
    #: what was asked for, for the summary and for `methods`
    given: tuple[str, ...] = field(default_factory=tuple)

    @property
    def linkage_keyword(self) -> str:
        return LINKAGES[self.linkage or DEFAULT_LINKAGE]

    def nofit(self, *, target: str) -> bool:
        """Was `nofit` ASKED FOR for this target?

        'auto' keeps what `analyze` always did and what the docstring of
        `_ana_cluster` explains: the ligand without fitting (that is what
        measures WHERE it is in the pocket) and the backbone with fitting
        (there the question is the conformation).

        It is not the same as `measures_position`: whether cpptraj honours it
        depends on the metric."""
        if self.fit == "fit":
            return False
        if self.fit == "nofit":
            return True
        return target == "ligand"

    def measures_position(self, *, target: str) -> bool:
        """Does this clustering group by WHERE the molecule is?

        Only if `nofit` was asked for AND the metric honours it. F945
        (scientific review of 2026-12-30), measured on cpptraj V7.6.2 with
        three frames where the third is the first translated 8 A: `rms nofit`
        gives a cluster distance of 7.950 and `dme` gives 0.000. DME only
        measures intramolecular distances, and `qrmsd` accepts `nofit` and
        reports "best-fit" anyway (no warning). With either of them the
        clustering is conformational, whatever the flags say."""
        return self.nofit(target=target) and self.metric in METRICS_WITH_NOFIT

    def fit_description(self, *, target: str) -> str:
        """How the fitting of this target is reported (summary.json,
        `methods`). It says what cpptraj DID, not what was asked for."""
        if self.metric == "dme":
            return "invariant to rotation and translation (DME)"
        if self.metric == "qrmsd":
            return "best-fit (cpptraj has no nofit for qrmsd)"
        return "nofit" if self.nofit(target=target) else "fit"


# --------------------------------------------------------------------------- #
# From the console to the configuration                                        #
# --------------------------------------------------------------------------- #
def build(args) -> ClusterCfg:
    """Reads the flags, validates them against the table and returns the
    configuration. Everything that can be decided WITHOUT the topology is
    decided here; what needs the prmtop goes to `check_against_system`."""
    def g(dest):
        return getattr(args, dest, None)

    cl = ClusterCfg(
        algorithm=(g("cluster_algorithm") or DEFAULT_ALGORITHM),
        clusters=_positive(g("clusters"), DEFAULT_CLUSTERS, "--clusters"),
        clusters_given=g("clusters") is not None,
        sieve=_sieve(g("sieve")),
        epsilon=_float(g("cluster_epsilon"), "--cluster-epsilon",
                       positive=True,
                       what="a distance in A, with the chosen metric"),
        linkage=g("cluster_linkage"),
        epsilonplot=bool(g("cluster_epsilonplot")),
        minpoints=_positive_or_none(g("cluster_minpoints"),
                                    "--cluster-minpoints"),
        kdist=_positive_or_none(g("cluster_kdist"), "--cluster-kdist"),
        randompoint=bool(g("cluster_randompoint")),
        kseed=g("cluster_kseed"),
        maxit=_positive_or_none(g("cluster_maxit"), "--cluster-maxit"),
        noise=bool(g("cluster_noise")),
        choosepoints=g("cluster_choosepoints"),
        distancecut=_float(g("cluster_distancecut"), "--cluster-distancecut",
                           what="a distance in A, read off the decision "
                                "graph"),
        densitycut=_float(g("cluster_densitycut"), "--cluster-densitycut",
                          what="a local density, read off the decision "
                               "graph"),
        gauss=bool(g("cluster_gauss")),
        metric=(g("cluster_metric") or DEFAULT_METRIC),
        mass=bool(g("cluster_mass")),
        fit=(g("cluster_fit") or "auto"),
        mask=g("cluster_mask"),
        bb_mask=g("cluster_bb_mask"),
        include_h=bool(g("cluster_include_h")),
        sieve_random=bool(g("cluster_sieve_random")),
        sieve_seed=g("cluster_sieve_seed"),
        sieve_restore=g("cluster_sieve_restore"),
        repsilon=_float(g("cluster_repsilon"), "--cluster-repsilon",
                        positive=True, what="a distance in A"),
        bestrep=g("cluster_bestrep"),
        savenreps=_positive_or_none(g("cluster_savenreps"),
                                    "--cluster-savenreps"),
        pairwise_cache=g("cluster_pairwise_cache"),
        silhouette=bool(g("cluster_silhouette")),
        pop_vs_time=bool(g("cluster_pop_vs_time")),
        avgout=bool(g("cluster_avgout")),
    )
    cl.given = tuple(o.flag for o in OPTIONS if _was_given(args, o))
    _check_algorithm(cl)
    _check_belongs(args, cl)
    _check_required(cl)
    _check_metric(cl)
    _check_sieve(cl)
    _check_masks(cl, args)
    return cl


def _was_given(args, o: Opt) -> bool:
    """Did the console (or --config) set this option?

    A `store_true` cannot tell "not passed" from "off", which is exactly the
    convention `config.merge_config_into_args` documents: False = not given."""
    v = getattr(args, o.dest, None)
    return v not in (None, False)


def _check_algorithm(cl: ClusterCfg) -> None:
    if cl.algorithm not in ALGORITHMS:
        raise PreflightError(
            f"--cluster-algorithm {cl.algorithm}: cpptraj has "
            + ", ".join(ALGORITHMS) + ".")


def _check_belongs(args, cl: ClusterCfg) -> None:
    """F941: a parameter of ANOTHER method does not go through silently.

    cpptraj ignores a keyword that its algorithm does not use, so
    `kmeans epsilon 2.0` ran happily with the DEFAULT number of clusters and
    nobody was told that the epsilon had done nothing."""
    for o in OPTIONS:
        if set(o.algorithms) == set(ALGORITHMS) or not _was_given(args, o):
            continue
        if cl.algorithm in o.algorithms:
            continue
        raise PreflightError(
            f"[analyze] {o.flag} is a parameter of "
            + " / ".join(o.algorithms)
            + f", and this run asks for --cluster-algorithm {cl.algorithm}.\n"
            f"  {o.flag}: {o.doc}.\n"
            "  What this method takes: "
            + ", ".join(x.flag for x in OPTIONS
                        if cl.algorithm in x.algorithms
                        and set(x.algorithms) != set(ALGORITHMS))
            + ".")


def _check_required(cl: ClusterCfg) -> None:
    """What cpptraj makes mandatory for the chosen algorithm.

    `--clusters` is not asked for again: `analyze` has had a default of
    DEFAULT_CLUSTERS since it existed, and kmeans gets it."""
    if cl.kdist is not None:
        # The K-dist pass clusters NOTHING: "You supply the same distance
        # metric and sieve parameters you want to use for the actual
        # clustering, but nothing else" (Amber25 p. 858). Anything that only
        # means something for a real clustering would be dropped in silence.
        useless = [f for f, v in (("--cluster-minpoints", cl.minpoints),
                                  ("--cluster-epsilon", cl.epsilon),
                                  ("--cluster-silhouette", cl.silhouette),
                                  ("--cluster-pop-vs-time", cl.pop_vs_time),
                                  ("--cluster-avgout", cl.avgout),
                                  ("--cluster-bestrep", cl.bestrep),
                                  ("--cluster-savenreps", cl.savenreps))
                   if v not in (None, False)]
        if useless:
            raise PreflightError(
                "[analyze] --cluster-kdist writes the K-dist plot and "
                "clusters NOTHING (Amber25 manual, p. 858: the metric and "
                "the sieve, \"but nothing else\"), so "
                + ", ".join(useless) + " would be thrown away:\n"
                "  that pass is how you CHOOSE minpoints and epsilon. Run it "
                "alone, read epsilon off the plot where the curve flattens, "
                "and come back with --cluster-minpoints K --cluster-epsilon "
                "<e>.")
        return
    missing = [o for o in OPTIONS
               if cl.algorithm in o.required_for
               and o.dest != "clusters"
               and getattr(cl, _FIELD.get(o.dest, o.dest), None) is None]
    if missing:
        raise PreflightError(
            f"[analyze] --cluster-algorithm {cl.algorithm} needs "
            + " and ".join(o.flag for o in missing) + ":\n  "
            + "\n  ".join(f"{o.flag}: {o.doc}" for o in missing)
            + ("\n  To choose them, --cluster-kdist K writes the K-dist plot "
               "and clusters nothing: epsilon is read off it where the curve "
               "flattens and minpoints is K (Amber25 manual, p. 858)."
               if cl.algorithm == "dbscan" else
               "\n  It is a distance (A): the radius within which the local "
               "density of each frame is counted (Amber25 manual, p. 854)."))
    if cl.kseed is not None and not cl.randompoint:
        raise PreflightError(
            "[analyze] --cluster-kseed is the seed of --cluster-randompoint "
            "(cpptraj: `kmeans clusters <n> [randompoint [kseed <seed>]]`). "
            "Without it the initial points are not random and there is "
            "nothing to seed.")
    cuts = [f for f, v in (("--cluster-distancecut", cl.distancecut),
                           ("--cluster-densitycut", cl.densitycut))
            if v is not None]
    if cuts and cl.choosepoints != "manual":
        raise PreflightError(
            "[analyze] " + " and ".join(cuts) + " only mean something with "
            "--cluster-choosepoints manual: that is where cpptraj reads them "
            "(\"If choosepoints manual, points with minimum distance greater "
            "than or equal to <distcut> and density greater than or equal to "
            "<densitycut> will be chosen\").\n"
            "  Run it first without --cluster-choosepoints to get the "
            "decision graph, read the two cut-offs off it, and come back "
            "with --cluster-choosepoints manual.")
    if cl.algorithm == "hieragglo" and cl.clusters_given and cl.epsilon:
        raise PreflightError(
            "[analyze] hieragglo has two stopping criteria and you gave both: "
            "--clusters (stop when that many clusters remain) and "
            "--cluster-epsilon (stop when the minimum distance between "
            "clusters passes that value).\n"
            "  cpptraj does not document which one wins, so molechestra does not "
            "guess: pass one of the two.")


#: dest of the flag -> field of ClusterCfg, where they differ
_FIELD = {"cluster_epsilon": "epsilon", "cluster_minpoints": "minpoints",
          "cluster_kdist": "kdist", "cluster_maxit": "maxit",
          "cluster_kseed": "kseed", "cluster_choosepoints": "choosepoints",
          "cluster_distancecut": "distancecut",
          "cluster_densitycut": "densitycut", "cluster_linkage": "linkage"}


def _check_metric(cl: ClusterCfg) -> None:
    if cl.metric not in METRICS:
        raise PreflightError(
            f"--cluster-metric {cl.metric}: cpptraj has "
            + ", ".join(METRICS) + ".")
    if cl.mass and cl.metric not in METRICS_WITH_MASS:
        raise PreflightError(
            f"[analyze] --cluster-mass with --cluster-metric {cl.metric}: "
            f"cpptraj documents `mass` only for "
            + ", ".join(METRICS_WITH_MASS)
            + f". {cl.metric} is a distance-matrix RMSD and does not take "
              "it.")
    if cl.fit not in FIT_MODES:
        raise PreflightError(
            f"--cluster-fit {cl.fit}: " + ", ".join(FIT_MODES) + ".")
    if cl.fit != "auto" and cl.metric not in METRICS_WITH_NOFIT:
        # qrmsd is already a best fit and dme needs no fit: there is nothing
        # to switch, and letting it pass would promise something that is not
        # emitted
        if cl.fit == "nofit":
            raise PreflightError(
                f"[analyze] --cluster-fit nofit with --cluster-metric "
                f"{cl.metric}: cpptraj has no `nofit` for that metric "
                + ("(it is a BEST-FIT quaternion RMSD)" if cl.metric == "qrmsd"
                   else "(a distance-matrix RMSD is already invariant to "
                        "rotation and translation)") + ".")


def _check_sieve(cl: ClusterCfg) -> None:
    if cl.sieve_seed is not None and not cl.sieve_random:
        raise PreflightError(
            "[analyze] --cluster-sieve-seed only means something with "
            "--cluster-sieve-random: without it the sieve takes every Nth "
            "frame and there is no randomness to seed.")
    if cl.sieve_random and cl.sieve <= 0:
        raise PreflightError(
            "[analyze] --cluster-sieve-random without sieving (--sieve 0): "
            "there is nothing to pick at random.")
    if cl.sieve_random and cl.sieve_seed is None:
        cl.sieve_seed = SIEVE_SEED
    if cl.sieve_restore and cl.sieve_restore not in RESTORE:
        raise PreflightError(
            f"--cluster-sieve-restore {cl.sieve_restore}: "
            + ", ".join(RESTORE) + ".")
    if cl.bestrep and cl.bestrep not in BESTREP:
        raise PreflightError(
            f"--cluster-bestrep {cl.bestrep}: " + ", ".join(BESTREP) + ".")
    if cl.pairwise_cache and cl.pairwise_cache not in PAIRWISE_CACHE:
        raise PreflightError(
            f"--cluster-pairwise-cache {cl.pairwise_cache}: "
            + ", ".join(PAIRWISE_CACHE) + ".")
    if (cl.sieve_restore or cl.repsilon) and cl.sieve <= 0:
        raise PreflightError(
            "[analyze] --cluster-sieve-restore / --cluster-repsilon say how "
            "the SIEVED frames are put back, and this run does not sieve "
            "(--sieve 0).")
    if cl.repsilon is not None and cl.sieve_restore not in (
            "sievetoframe", "sievetocentroid"):
        raise PreflightError(
            "[analyze] --cluster-repsilon is the epsilon of sievetoframe / "
            "sievetocentroid; with any other way of putting the sieved "
            "frames back (closestcentroid is cpptraj's default for "
            "hieragglo/kmeans) nothing reads it.\n"
            "  Add --cluster-sieve-restore sievetoframe (slower and more "
            "accurate) or sievetocentroid.")


def _check_mask_shape(mask: str, flag: str) -> str:
    """F948: a mask goes VERBATIM into the cpptraj command, which is parsed by
    blanks.

    ':6 & !@/H' is therefore not one mask: cpptraj takes ':6' and a loose
    '!@/H' means every heavy atom of the SYSTEM. And a mask that is empty
    after stripping leaves the `cluster` command without one, which cpptraj
    reads as ALL the atoms (measured on V7.6.2: `Metric: RMSD (all atoms)`,
    `Mask [*]`) - the 'backbone clustering' would be the whole system, under
    the same file names."""
    clean = str(mask).strip()
    if not clean:
        raise PreflightError(
            f"[analyze] {flag}: the mask is empty. Without a mask cpptraj "
            "clusters ALL the atoms of the system and writes it under the "
            "same names.")
    if any(c.isspace() for c in clean):
        raise PreflightError(
            f"[analyze] {flag} '{mask}': a cpptraj mask cannot carry blanks - "
            "the command is parsed by blanks, so only the first piece would "
            "be the mask and the rest would be read as other keywords.\n"
            "  Write it without spaces: ':6&!@/H', '@CA,C,N', "
            "':1-10,20&!@/H'.")
    return clean


def _check_masks(cl: ClusterCfg, args) -> None:
    if cl.mask:
        cl.mask = _check_mask_shape(cl.mask, "--cluster-mask")
    if cl.bb_mask:
        cl.bb_mask = _check_mask_shape(cl.bb_mask, "--cluster-bb-mask")
    if cl.bb_mask and not getattr(args, "cluster_backbone", False):
        raise PreflightError(
            "[analyze] --cluster-bb-mask says which atoms of the PROTEIN are "
            "clustered, and this run does not cluster it. Add "
            "--cluster-backbone, or use --cluster-mask for the ligand.")
    if cl.mask and cl.include_h:
        raise PreflightError(
            "[analyze] --cluster-mask already says which atoms are "
            "clustered; --cluster-include-h only switches the DEFAULT mask "
            "of the ligand (its heavy atoms) to one with hydrogens. Pass one "
            "of the two.")


def check_against_system(cl: ClusterCfg, *, ligands, cluster_bb: bool) -> None:
    """What can only be checked once the prmtop has been read."""
    if cl.mask and len(ligands) > 1:
        raise PreflightError(
            "[analyze] --cluster-mask gives ONE mask and this system has "
            + str(len(ligands)) + " ligands in the site ("
            + ", ".join(ligands) + "): each one gets its own clustering, and "
            "the same mask would give the same series twice under different "
            "names.\n"
            "  Either leave the default (the heavy atoms of each ligand), or "
            "analyse one system per ligand.")
    if cl.mask and not ligands:
        raise PreflightError(
            "[analyze] --cluster-mask is the mask of the LIGAND clustering "
            "and this system has no ligand (--no-ligand): nothing would read "
            "it.\n"
            "  The atoms of the protein clustering are --cluster-bb-mask.")
    if cl.metric not in METRICS_WITH_NOFIT:
        # F945: a metric that does not honour `nofit` cannot answer "where is
        # the molecule in the pocket", which is what the ligand clustering is
        # for. Measured on cpptraj V7.6.2: `qrmsd nofit` reports "best-fit"
        # with no warning, and `dme` gives distance 0.000 between a frame and
        # the same frame translated 8 A.
        bad = [label for label, on, target in
               (("the ligand", bool(ligands), "ligand"),
                ("the backbone", bool(cluster_bb), "backbone"))
               if on and cl.nofit(target=target)]
        if bad:
            why = ("is a BEST-FIT quaternion RMSD and cpptraj gives it no "
                   "`nofit` (it accepts the keyword and reports `best-fit` "
                   "anyway)" if cl.metric == "qrmsd" else
                   "is a distance-MATRIX RMSD: it only measures distances "
                   "inside the mask, so it cannot see the molecule move in "
                   "the pocket (measured: 0.000 between a frame and the same "
                   "frame translated 8 A)")
            raise PreflightError(
                f"[analyze] --cluster-metric {cl.metric} " + why
                + ", but the clustering of " + " and ".join(bad)
                + " is measured WITHOUT fitting: that is what groups by "
                "WHERE the molecule sits in the pocket instead of by its "
                "internal conformation.\n"
                "  Use --cluster-metric rms or srmsd, or say explicitly that "
                "you want the conformational clustering with --cluster-fit "
                "fit.")


def settings(cl: ClusterCfg) -> dict:
    """How the clustering was defined, for `summary.json` and for `methods`.

    Same reason as the `natcontacts` block next to it in `report`: without
    the algorithm, the metric and the parameters, a population of clusters
    cannot be reproduced or cited. Only what was actually emitted goes in."""
    out = {"algorithm": cl.algorithm, "metric": cl.metric,
           "mass_weighted": cl.mass,
           # F949: always a number (0 = every frame). It used to turn into a
           # string there, and summary.json is read by other programs.
           "sieve": cl.sieve,
           # F946: a --cluster-kdist pass writes the K-dist plot and clusters
           # NOTHING. Without this the record said a DBSCAN had run.
           "clustered": cl.kdist is None}
    if cl.algorithm in ("hieragglo", "kmeans") and (
            cl.epsilon is None or cl.clusters_given):
        out["clusters"] = cl.clusters
    if cl.algorithm == "hieragglo":
        out["linkage"] = cl.linkage_keyword
    for key, val in (("epsilon", cl.epsilon), ("minpoints", cl.minpoints),
                     ("kdist", cl.kdist), ("maxit", cl.maxit),
                     ("kseed", cl.kseed),
                     ("choosepoints", cl.choosepoints),
                     ("distancecut", cl.distancecut),
                     ("densitycut", cl.densitycut),
                     ("sieveseed", cl.sieve_seed),
                     ("sieve_restore", cl.sieve_restore),
                     ("repsilon", cl.repsilon), ("bestrep", cl.bestrep),
                     ("savenreps", cl.savenreps)):
        if val is not None:
            out[key] = val
    for key, on in (("randompoint", cl.randompoint), ("noise", cl.noise),
                    ("gauss", cl.gauss), ("random_sieve", cl.sieve_random)):
        if on:
            out[key] = True
    # F945: the fit that cpptraj APPLIED, not the one that was asked for
    out["fit"] = {t: cl.fit_description(target=t)
                  for t in ("ligand", "backbone")}
    return out


def announce(cl: ClusterCfg, *, n_ligands: int) -> None:
    """Says out loud what is about to run and what it does NOT do.

    It is logged when the clustering runs and not when the configuration is
    built, so that it sits next to the cpptraj step it is about."""
    if cl.algorithm != DEFAULT_ALGORITHM or cl.given:
        LOG.info("analyze: clustering with %s%s (cpptraj `cluster`); metric "
                 "%s%s.", cl.algorithm,
                 f" [{', '.join(cl.given)}]" if cl.given else "",
                 cl.metric, ", mass-weighted" if cl.mass else "")
    if cl.fit == "fit" and n_ligands:
        LOG.warning(
            "analyze: --cluster-fit fit on the ligand changes the question: "
            "fitting each frame onto the others groups by the INTERNAL "
            "CONFORMATION of the molecule, not by its binding mode. For a "
            "rigid ligand that says almost nothing; the binding modes are "
            "the default (nofit).")
    if cl.kdist is not None:
        LOG.warning(
            "analyze: --cluster-kdist %d writes the K-dist plot ONLY: cpptraj "
            "does not cluster in this pass (Amber25 manual, p. 858). Read "
            "epsilon off the plot where the curve flattens, use minpoints = "
            "%d, and run it again with --cluster-minpoints/--cluster-epsilon.",
            cl.kdist, cl.kdist)
    if cl.algorithm == "dpeaks" and not cl.choosepoints:
        LOG.warning(
            "analyze: dpeaks without --cluster-choosepoints writes the "
            "decision graph (density vs distance) and clusters NOTHING. "
            "Choose the cut-offs on that plot and run it again with "
            "--cluster-choosepoints manual --cluster-distancecut X "
            "--cluster-densitycut Y.")
    if cl.sieve_random:
        LOG.info("analyze: random sieving with sieveseed %d (cpptraj's "
                 "default is the wall-clock time, which would give different "
                 "clusters on every run).", cl.sieve_seed)
    if cl.sieve <= 0:
        LOG.warning(
            "analyze: --sieve 0: every frame is clustered. The pairwise "
            "matrix grows as N^2 and a production run of tens of thousands "
            "of frames does not fit in memory (--cluster-pairwise-cache disk "
            "puts it on disk, slowly).")


# --------------------------------------------------------------------------- #
# The masks                                                                    #
# --------------------------------------------------------------------------- #
def ligand_mask(cl: ClusterCfg, topo, resname: str) -> str:
    """Atoms of the LIGAND clustering.

    By default its HEAVY atoms (`constants.HEAVY_ATOMS`): the hydrogens add
    3N coordinates that only say how the methyls rotate and would dominate
    the RMSD without saying anything about the pose. The selection is by
    ELEMENT (F982): `@H=` is a name wildcard and would drop a mercury."""
    if cl.mask:
        return cl.mask
    base = topo.mask_of_ligand(resname)
    return base if cl.include_h else f"{base}{HEAVY_ATOMS}"


#: shortcuts of --cluster-bb-mask, appended to the mask of the protein
BB_SHORTCUTS: dict[str, str] = {
    "ca": "@CA",                 # what `analyze` has always clustered
    "backbone": "@CA,C,N",       # the backbone of the RMSD fit
    "heavy": HEAVY_ATOMS,        # every heavy atom, side chains included
}


def backbone_mask(cl: ClusterCfg, topo) -> str:
    """Atoms of the PROTEIN clustering.

    `@CA` by default, which is what it always was. The shortcuts are resolved
    against the protein mask; anything else is taken as a cpptraj mask and
    used verbatim."""
    spec = (cl.bb_mask or "ca").strip()
    suffix = BB_SHORTCUTS.get(spec.lower())
    return f"{topo.mask_protein}{suffix}" if suffix else spec


# --------------------------------------------------------------------------- #
# The cpptraj command                                                          #
# --------------------------------------------------------------------------- #
def command(cl: ClusterCfg, *, name: str, mask: str, target: str,
            prefix: str, repout: str, repdir: str, crdset: str = "CRD") -> str:
    """The whole `cluster ...` command, with its continuation lines.

    `prefix` is the stem of the .dat files (e.g. `data/clust_lig`), `repout`
    the prefix of the representative PDBs and `repdir` the folder they live
    in (where the average structures go as well)."""
    head = " ".join(x for x in (
        f"cluster {name} crdset {crdset} {mask}",
        _metric_block(cl, target=target),
        _algorithm_block(cl, prefix=prefix),
        _sieve_block(cl),
        _bestrep_block(cl),
        f"pairwisecache {cl.pairwise_cache}" if cl.pairwise_cache else "",
    ) if x)
    if cl.kdist is not None:
        # "You supply the same distance metric and sieve parameters you want
        # to use for the actual clustering, but nothing else" (Amber25
        # manual, p. 858). Nothing is clustered, so there is no summary, no
        # info and no representatives to write.
        return f"{head}\n"
    out = (f"  out {prefix}.dat summary {prefix}_summary.dat "
           f"info {prefix}_info.dat")
    coords = f"  repout {repout} repfmt pdb"
    extra = _diagnostics(cl, prefix=prefix, repdir=repdir)
    return f"{head} \\\n{out} \\\n{coords}{extra}\n"


def _metric_block(cl: ClusterCfg, *, target: str) -> str:
    """`{dme|rms|srmsd|qrmsd} [mass] [nofit]`, in the order of the manual."""
    parts = [cl.metric]
    if cl.mass and cl.metric in METRICS_WITH_MASS:
        parts.append("mass")
    if cl.nofit(target=target) and cl.metric in METRICS_WITH_NOFIT:
        parts.append("nofit")
    return " ".join(parts)


def _algorithm_block(cl: ClusterCfg, *, prefix: str) -> str:
    """The algorithm and its own parameters, in the order of the manual."""
    if cl.algorithm == "hieragglo":
        parts = ["hieragglo"]
        if cl.epsilon is not None:
            parts.append(f"epsilon {_n(cl.epsilon)}")
        # with an epsilon and no explicit --clusters the default count is NOT
        # emitted: it would silently override the criterion that was asked for
        if cl.epsilon is None or cl.clusters_given:
            parts.append(f"clusters {cl.clusters}")
        parts.append(cl.linkage_keyword)
        if cl.epsilonplot:
            parts.append(f"epsilonplot {prefix}_epsilon.dat")
        return " ".join(parts)
    if cl.algorithm == "kmeans":
        parts = ["kmeans", f"clusters {cl.clusters}"]
        if cl.randompoint:
            parts.append("randompoint")
            if cl.kseed is not None:
                parts.append(f"kseed {cl.kseed}")
        if cl.maxit is not None:
            parts.append(f"maxit {cl.maxit}")
        return " ".join(parts)
    if cl.algorithm == "dbscan":
        parts = ["dbscan"]
        if cl.kdist is not None:
            # the K-dist pass takes only the metric and the sieve
            return f"dbscan kdist {cl.kdist} kfile {prefix}_kdist"
        parts.append(f"minpoints {cl.minpoints}")
        parts.append(f"epsilon {_n(cl.epsilon)}")
        return " ".join(parts)
    parts = ["dpeaks", f"epsilon {_n(cl.epsilon)}"]
    if cl.noise:
        parts.append("noise")
    parts.append(f"dvdfile {prefix}_dvd.dat")
    if cl.choosepoints:
        parts.append(f"choosepoints {cl.choosepoints}")
    if cl.distancecut is not None:
        parts.append(f"distancecut {_n(cl.distancecut)}")
    if cl.densitycut is not None:
        parts.append(f"densitycut {_n(cl.densitycut)}")
    if cl.choosepoints == "auto":
        parts.append(f"runavg {prefix}_runavg.dat")
        parts.append(f"deltafile {prefix}_delta.dat")
    if cl.gauss:
        parts.append("gauss")
    return " ".join(parts)


def _sieve_block(cl: ClusterCfg) -> str:
    """`sieve <#> [sieveseed <#>] [random] [{restore}] [repsilon <e>]`."""
    if cl.sieve <= 0:
        return ""
    parts = [f"sieve {cl.sieve}"]
    if cl.sieve_seed is not None:
        parts.append(f"sieveseed {cl.sieve_seed}")
    if cl.sieve_random:
        parts.append("random")
    if cl.sieve_restore:
        parts.append(cl.sieve_restore)
    if cl.repsilon is not None:
        parts.append(f"repsilon {_n(cl.repsilon)}")
    return " ".join(parts)


def _bestrep_block(cl: ClusterCfg) -> str:
    parts = []
    if cl.bestrep:
        parts.append(f"bestrep {cl.bestrep}")
    if cl.savenreps is not None:
        parts.append(f"savenreps {cl.savenreps}")
    return " ".join(parts)


def _diagnostics(cl: ClusterCfg, *, prefix: str, repdir: str) -> str:
    parts = []
    if cl.silhouette:
        parts.append(f"sil {prefix}_sil")
    if cl.pop_vs_time:
        parts.append(f"cpopvtime {prefix}_pop.dat")
    if cl.avgout:
        parts.append(f"avgout {repdir}/avg avgfmt pdb")
    return f" \\\n  {' '.join(parts)}" if parts else ""


# --------------------------------------------------------------------------- #
# Small helpers                                                                #
# --------------------------------------------------------------------------- #
def _n(x) -> str:
    """A number as cpptraj reads it (a dot, never a comma)."""
    return f"{float(x):g}" if float(x) != int(float(x)) else f"{float(x):.1f}"


def _float(v, flag: str, *, positive: bool = False, what: str = ""):
    """F949: the integers went through `_positive` and the floats through
    nothing. A negative epsilon meets the hieragglo stopping criterion at the
    first step, and since an epsilon suppresses the default `clusters N`
    there is nothing left to catch it: the run comes out degenerate in
    silence."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise PreflightError(f"{flag} {v}: a number was expected.") from None
    if v < 0 or (positive and v == 0):
        raise PreflightError(
            f"{flag} {v:g}: it has to be "
            + ("positive" if positive else "0 or more")
            + (f" ({what})" if what else "") + ".")
    return v


def _positive(v, default: int, flag: str) -> int:
    if v is None:
        return default
    v = int(v)
    if v < 1:
        raise PreflightError(f"{flag} {v}: it has to be 1 or more.")
    return v


def _positive_or_none(v, flag: str):
    return None if v is None else _positive(v, 0, flag)


def _sieve(v) -> int:
    if v is None:
        return DEFAULT_SIEVE
    v = int(v)
    if v < 0:
        raise PreflightError(
            f"--sieve {v}: it has to be 0 (cluster every frame) or more.")
    return v
