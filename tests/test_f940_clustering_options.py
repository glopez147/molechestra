"""The clustering is no longer one hard-wired algorithm (F940-F944).

`analyze` always emitted the same cpptraj line -`rms nofit hieragglo clusters
<N> averagelinkage sieve <N>`- and the only knobs were `--clusters` and
`--sieve`. cpptraj documents four algorithms, each with its own parameters,
four distance metrics and a whole sieving/representative machinery, and none
of it could be reached from the console.

  * F940: the algorithm is chosen (`--cluster-algorithm`) and every parameter
    the manual gives it can be passed. The default run does not change.
  * F941: a parameter of the wrong algorithm aborts and says which method it
    belongs to (`--cluster-epsilon` with kmeans, `--clusters` with dbscan).
  * F942: the distance metric is chosen; `mass`/`nofit` are only emitted for
    the metrics that document them, and `qrmsd` with `nofit` aborts because
    cpptraj has no `nofit` for it and the binding-mode clustering would
    silently become a conformational one.
  * F943: the atom selection is no longer hard-wired (`--cluster-mask`,
    `--cluster-bb-mask`, `--cluster-include-h`).
  * F944: sieving, best representative and pairwise cache are reachable, and
    `--cluster-sieve-random` gets a fixed seed so the run stays reproducible
    (cpptraj's default seed is the wall-clock time).

SOURCES of every keyword and every default (nothing here is invented):
  * `cpptraj help cluster` of CPPTRAJ V7.6.2, the binary AmberTools 26 ships
    (measured on the WSL env `ambertools26`).
  * Amber 2025 Reference Manual, section 37.12.5 `cluster`, pp. 852-860.
  * Amber-MD/cpptraj `doc/cpptraj.lyx` (same text, with the descriptions).

Pure Python: neither AmberTools nor RDKit are needed.
"""

from __future__ import annotations

import pytest

from molechestra import cli, pipeline
from molechestra.analysis import clustering
from molechestra.errors import PreflightError

RESNAMES = ("ALA",) * 4 + ("NDP", "LIG", "ETH", "WAT")


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _prmtop(work, resnames, name="S.prmtop"):
    """A minimal prmtop: only RESIDUE_LABEL, which is what the masks read."""
    work.mkdir(parents=True, exist_ok=True)
    p = work / name
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG TITLE", "%FORMAT(20a4)", "fake",
             "%FLAG POINTERS", "%FORMAT(10I8)", "       1",
             "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    row = ""
    for i, r in enumerate(resnames):
        row += f"{r:<4}"
        if (i + 1) % 20 == 0:
            lines.append(row)
            row = ""
    if row:
        lines.append(row)
    lines += ["%FLAG RADIUS_SET", "%FORMAT(1a80)", "modified"]
    p.write_text("\n".join(lines) + "\n")
    return p


def _system(tmp_path, resnames=RESNAMES):
    work = tmp_path / "S"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames), name="S.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    return work


def _cfg(work, *argv):
    from molechestra.s12_analyze import _build_cfg
    args = cli.build_parser().parse_args(
        ["analyze", "-o", str(work), "--ref", "first", "--cpptraj", "cpptraj",
         "--cof-resname", "NDP", *argv])
    cfg = _build_cfg(pipeline.make_ctx(args))
    cfg.trajs = [[work / "rep1" / "md.nc"]]
    return cfg


def _script(cfg, monkeypatch):
    from molechestra.analysis import calculations
    out: dict[str, str] = {}
    monkeypatch.setattr(calculations._cp, "_cpptraj",
                        lambda c, name, s, tag=None: out.update({name: s}))
    calculations._ana_cluster(cfg)
    return "\n".join(out.values())


def _cluster_line(script, name="CLIG"):
    """The `cluster <name> ...` command, with its continuation lines joined."""
    joined = script.replace("\\\n", " ")
    for line in joined.splitlines():
        if line.startswith(f"cluster {name} "):
            return " ".join(line.split())
    raise AssertionError(f"there is no 'cluster {name}' in:\n{script}")


# --------------------------------------------------------------------------- #
# F940: the default run does not change                                        #
# --------------------------------------------------------------------------- #
def test_f940_the_default_command_is_the_one_that_always_ran(tmp_path,
                                                             monkeypatch):
    """CLAUDE.md: the defaults are not changed without an explicit request.
    What ran before this change was `rms nofit hieragglo clusters 5
    averagelinkage sieve 10` for the ligand and the same WITH fitting for the
    backbone."""
    cfg = _cfg(_system(tmp_path), "--cluster-backbone")
    s = _script(cfg, monkeypatch)
    lig = _cluster_line(s, "CLIG")
    assert "rms nofit hieragglo clusters 5 averagelinkage sieve 10" in lig
    bb = _cluster_line(s, "CBB")
    assert "rms hieragglo clusters 5 averagelinkage sieve 10" in bb
    assert "nofit" not in bb
    # and the outputs it always wrote are still there
    assert "summary analysis/data/clust_lig_summary.dat" in lig
    assert "repout analysis/clusters_lig/lig repfmt pdb" in lig


def test_f940_hieragglo_is_the_declared_default():
    assert clustering.DEFAULT_ALGORITHM == "hieragglo"
    assert clustering.DEFAULT_LINKAGE == "average"
    assert clustering.ALGORITHMS == ("hieragglo", "kmeans", "dbscan", "dpeaks")


# --------------------------------------------------------------------------- #
# F940: every algorithm of the manual, with its own parameters                 #
# --------------------------------------------------------------------------- #
def test_f940_kmeans_emits_its_own_parameters(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "kmeans",
               "--clusters", "7", "--cluster-randompoint",
               "--cluster-kseed", "42", "--cluster-maxit", "250")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "kmeans clusters 7 randompoint kseed 42 maxit 250" in lig
    assert "hieragglo" not in lig and "averagelinkage" not in lig


def test_f940_dbscan_emits_minpoints_and_epsilon(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "dbscan",
               "--cluster-minpoints", "4", "--cluster-epsilon", "2.5")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "dbscan minpoints 4 epsilon 2.5" in lig
    # dbscan has no 'clusters': the default 5 must NOT leak into the command
    assert " clusters " not in lig


def test_f940_dpeaks_emits_epsilon_and_the_decision_graph(tmp_path,
                                                          monkeypatch):
    """Without `choosepoints` cpptraj only writes the density-vs-distance
    plot (the decision graph), which is the recommended first pass
    (Amber25 manual, p. 858). The file has to be written somewhere."""
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "dpeaks",
               "--cluster-epsilon", "3.0")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "dpeaks epsilon 3.0" in lig
    assert "dvdfile analysis/data/clust_lig_dvd.dat" in lig


def test_f940_dpeaks_manual_cutoffs(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "dpeaks",
               "--cluster-epsilon", "3.0", "--cluster-choosepoints", "manual",
               "--cluster-distancecut", "2.0", "--cluster-densitycut", "20",
               "--cluster-noise", "--cluster-gauss")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "choosepoints manual" in lig
    assert "distancecut 2.0" in lig and "densitycut 20" in lig
    assert " noise" in lig and " gauss" in lig


def test_f940_hieragglo_linkages(tmp_path, monkeypatch):
    for asked, keyword in (("single", "linkage"),
                           ("average", "averagelinkage"),
                           ("complete", "complete")):
        cfg = _cfg(_system(tmp_path / asked), "--cluster-linkage", asked)
        lig = _cluster_line(_script(cfg, monkeypatch))
        assert f"clusters 5 {keyword} " in lig, asked


def test_f940_hieragglo_can_stop_on_epsilon_instead_of_a_count(tmp_path,
                                                               monkeypatch):
    """With `--cluster-epsilon` and no explicit `--clusters`, the default
    count must NOT be emitted: it would silently override the criterion the
    user asked for."""
    cfg = _cfg(_system(tmp_path), "--cluster-epsilon", "1.5")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "hieragglo epsilon 1.5 averagelinkage" in lig
    assert " clusters " not in lig


def test_f940_epsilonplot_is_written_where_the_data_live(tmp_path,
                                                         monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-epsilonplot")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "epsilonplot analysis/data/clust_lig_epsilon.dat" in lig


def test_f940_kdist_only_writes_the_plot(tmp_path, monkeypatch, caplog):
    """`cluster C0 dbscan kdist 4 ...` writes the K-dist plot and does NOT
    cluster (Amber25 manual, p. 858). minpoints/epsilon are not required
    there, and the user has to be told nothing was clustered."""
    import logging
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "dbscan",
               "--cluster-kdist", "4")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        lig = _cluster_line(_script(cfg, monkeypatch))
    assert "dbscan kdist 4 kfile analysis/data/clust_lig_kdist" in lig
    assert " minpoints " not in lig
    assert "kdist" in caplog.text.lower()
    # "You supply the same distance metric and sieve parameters ... but
    # nothing else": no summary, no info, no representatives of a clustering
    # that did not happen
    assert "summary" not in lig and "repout" not in lig
    assert "rms nofit" in lig and "sieve 10" in lig


# --------------------------------------------------------------------------- #
# F941: a parameter of another method aborts, saying which method it is        #
# --------------------------------------------------------------------------- #
def test_f941_epsilon_with_kmeans_aborts_naming_the_methods(tmp_path):
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--cluster-algorithm", "kmeans",
             "--cluster-epsilon", "2.0")
    msg = str(e.value)
    assert "--cluster-epsilon" in msg and "kmeans" in msg
    assert "hieragglo" in msg and "dbscan" in msg and "dpeaks" in msg


def test_f941_clusters_with_dbscan_aborts_naming_the_methods(tmp_path):
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--cluster-algorithm", "dbscan",
             "--cluster-minpoints", "4", "--cluster-epsilon", "2.0",
             "--clusters", "6")
    msg = str(e.value)
    assert "--clusters" in msg and "dbscan" in msg
    assert "hieragglo" in msg and "kmeans" in msg


def test_f941_linkage_only_with_hieragglo(tmp_path):
    with pytest.raises(PreflightError, match="--cluster-linkage"):
        _cfg(_system(tmp_path), "--cluster-algorithm", "kmeans",
             "--clusters", "5", "--cluster-linkage", "complete")


def test_f941_kmeans_needs_a_cluster_count(tmp_path, monkeypatch):
    """`clusters <n>` is mandatory for kmeans in cpptraj. `analyze` has a
    default of 5, so it is not asked for again -but it IS emitted."""
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "kmeans")
    assert "kmeans clusters 5" in _cluster_line(_script(cfg, monkeypatch))


def test_f941_dbscan_without_its_parameters_aborts(tmp_path):
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--cluster-algorithm", "dbscan")
    msg = str(e.value)
    assert "--cluster-minpoints" in msg and "--cluster-epsilon" in msg


def test_f941_dpeaks_without_epsilon_aborts(tmp_path):
    with pytest.raises(PreflightError, match="--cluster-epsilon"):
        _cfg(_system(tmp_path), "--cluster-algorithm", "dpeaks")


def test_f941_hieragglo_refuses_the_two_stopping_criteria_at_once(tmp_path):
    """cpptraj does not document which one wins when both are given; molechestra
    does not guess."""
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--clusters", "5", "--cluster-epsilon", "1.5")
    assert "--clusters" in str(e.value) and "--cluster-epsilon" in str(e.value)


def test_f940_kdist_with_the_parameters_it_is_meant_to_choose_aborts(tmp_path):
    """The K-dist pass takes "the metric and the sieve, but nothing else":
    anything else would be thrown away without a word."""
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--cluster-algorithm", "dbscan",
             "--cluster-kdist", "4", "--cluster-minpoints", "4",
             "--cluster-epsilon", "2.0")
    msg = str(e.value)
    assert "--cluster-minpoints" in msg and "--cluster-epsilon" in msg
    with pytest.raises(PreflightError, match="--cluster-silhouette"):
        _cfg(_system(tmp_path / "b"), "--cluster-algorithm", "dbscan",
             "--cluster-kdist", "4", "--cluster-silhouette")


def test_f941_kseed_without_randompoint_aborts(tmp_path):
    """`kseed` is the seed of `randompoint` (`kmeans clusters <n>
    [randompoint [kseed <seed>]]`): on its own cpptraj would read it and do
    nothing with it."""
    with pytest.raises(PreflightError, match="--cluster-randompoint"):
        _cfg(_system(tmp_path), "--cluster-algorithm", "kmeans",
             "--cluster-kseed", "42")


def test_f941_dpeaks_cutoffs_need_choosepoints_manual(tmp_path):
    """"If choosepoints manual, points with minimum distance >= <distcut> and
    density >= <densitycut> will be chosen" - without it they are read and
    ignored."""
    with pytest.raises(PreflightError, match="--cluster-choosepoints"):
        _cfg(_system(tmp_path), "--cluster-algorithm", "dpeaks",
             "--cluster-epsilon", "3.0", "--cluster-distancecut", "2.0")


def test_f941_an_unknown_algorithm_aborts_listing_them(tmp_path):
    with pytest.raises(SystemExit):
        _cfg(_system(tmp_path), "--cluster-algorithm", "kmedoids")


# --------------------------------------------------------------------------- #
# F942: the distance metric                                                    #
# --------------------------------------------------------------------------- #
def test_f942_srmsd_and_mass(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-metric", "srmsd",
               "--cluster-mass")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "srmsd mass nofit hieragglo" in lig


def test_f942_dme_does_not_emit_nofit(tmp_path, monkeypatch):
    """DME is a distance-matrix RMSD: it is invariant to rotation and
    translation, and cpptraj documents no `nofit` for it. (That is also why
    it has to be asked for explicitly on a ligand: F945.)"""
    cfg = _cfg(_system(tmp_path), "--cluster-metric", "dme",
               "--cluster-fit", "fit")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "dme hieragglo" in lig and "nofit" not in lig


def test_f942_mass_with_dme_aborts(tmp_path):
    with pytest.raises(PreflightError, match="--cluster-mass"):
        _cfg(_system(tmp_path), "--cluster-metric", "dme", "--cluster-mass")


def test_f942_qrmsd_without_an_explicit_fit_aborts(tmp_path):
    """The ligand clustering is `nofit` on purpose (WHERE it sits in the
    pocket). cpptraj has no `nofit` for qrmsd, so using it would silently turn
    that into a conformational clustering."""
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--cluster-metric", "qrmsd")
    assert "qrmsd" in str(e.value) and "nofit" in str(e.value)


def test_f942_qrmsd_with_an_explicit_fit_is_accepted(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-metric", "qrmsd",
               "--cluster-fit", "fit")
    assert "qrmsd hieragglo" in _cluster_line(_script(cfg, monkeypatch))


def test_f942_fit_on_the_ligand_is_a_change_of_question(tmp_path, monkeypatch,
                                                        caplog):
    import logging
    cfg = _cfg(_system(tmp_path), "--cluster-fit", "fit")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        lig = _cluster_line(_script(cfg, monkeypatch))
    assert "nofit" not in lig
    assert "conformation" in caplog.text.lower()


def test_f942_nofit_can_be_asked_for_the_backbone_too(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-backbone", "--cluster-fit",
               "nofit")
    assert "nofit" in _cluster_line(_script(cfg, monkeypatch), "CBB")


# --------------------------------------------------------------------------- #
# F943: the atom selection                                                     #
# --------------------------------------------------------------------------- #
def test_f943_the_ligand_is_heavy_atoms_by_default(tmp_path, monkeypatch):
    lig = _cluster_line(_script(_cfg(_system(tmp_path)), monkeypatch))
    assert ":6&!@H=" in lig


def test_f943_hydrogens_can_be_included(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-include-h")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "crdset CRD :6 " in lig and "&!@H=" not in lig


def test_f943_an_explicit_ligand_mask_is_used_verbatim(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-mask", ":6@C1,C2,N1")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "crdset CRD :6@C1,C2,N1 " in lig


def test_f943_an_explicit_ligand_mask_with_two_ligands_aborts(tmp_path):
    """One mask cannot name two different molecules: the second series would
    be a copy of the first with another name."""
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--extra-ligand", "CCO:ETH",
             "--analyze-ligand", "each", "--cluster-mask", ":6&!@H=")
    assert "--cluster-mask" in str(e.value)


def test_f943_the_backbone_mask_has_shortcuts(tmp_path, monkeypatch):
    for asked, expected in (("ca", "@CA"),
                            ("backbone", "@CA,C,N"),
                            ("heavy", "&!@H=")):
        cfg = _cfg(_system(tmp_path / asked), "--cluster-backbone",
                   "--cluster-bb-mask", asked)
        bb = _cluster_line(_script(cfg, monkeypatch), "CBB")
        assert f"crdset CRD :1-4{expected} " in bb, asked


def test_f943_the_backbone_mask_can_be_written_out(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-backbone",
               "--cluster-bb-mask", ":1-3@CA")
    assert "crdset CRD :1-3@CA " in _cluster_line(_script(cfg, monkeypatch),
                                                  "CBB")


def test_f943_a_backbone_mask_without_the_backbone_clustering_aborts(tmp_path):
    with pytest.raises(PreflightError, match="--cluster-backbone"):
        _cfg(_system(tmp_path), "--cluster-bb-mask", "heavy")


# --------------------------------------------------------------------------- #
# F944: sieving, representatives and cache                                     #
# --------------------------------------------------------------------------- #
def test_f944_random_sieving_gets_a_fixed_seed(tmp_path, monkeypatch, caplog):
    """cpptraj seeds random sieving with the WALL-CLOCK TIME when `sieveseed`
    is not given (Amber25 manual, p. 856), so two runs of the same analysis
    would not give the same clusters. PROJECT.md §2 asks for fixed seeds."""
    import logging
    cfg = _cfg(_system(tmp_path), "--cluster-sieve-random")
    with caplog.at_level(logging.INFO, logger="molechestra"):
        lig = _cluster_line(_script(cfg, monkeypatch))
    assert f"sieve 10 sieveseed {clustering.SIEVE_SEED} random" in lig
    assert "sieveseed" in caplog.text


def test_f944_the_sieve_seed_can_be_given(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-sieve-random",
               "--cluster-sieve-seed", "7")
    assert "sieveseed 7 random" in _cluster_line(_script(cfg, monkeypatch))


def test_f944_a_seed_without_random_sieving_aborts(tmp_path):
    with pytest.raises(PreflightError, match="--cluster-sieve-random"):
        _cfg(_system(tmp_path), "--cluster-sieve-seed", "7")


def test_f944_how_sieved_frames_are_restored(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-sieve-restore", "sievetoframe",
               "--cluster-repsilon", "2.0")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "sievetoframe repsilon 2.0" in lig


def test_f944_repsilon_needs_a_restore_method_that_uses_it(tmp_path):
    """"Epsilon to use for sievetoframe/sievetocentroid": with the default
    (closestcentroid for hieragglo/kmeans) nothing reads it."""
    with pytest.raises(PreflightError, match="--cluster-sieve-restore"):
        _cfg(_system(tmp_path), "--cluster-repsilon", "2.0")


def test_f944_best_representative_and_how_many(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-bestrep", "cumulative_nosieve",
               "--cluster-savenreps", "3")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "bestrep cumulative_nosieve savenreps 3" in lig


def test_f944_the_pairwise_cache_can_go_to_disk(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-pairwise-cache", "disk")
    assert "pairwisecache disk" in _cluster_line(_script(cfg, monkeypatch))


def test_f944_sieving_can_be_switched_off(tmp_path, monkeypatch):
    """`--sieve 0`: cluster every frame. Without sieving the pairwise matrix
    of a long trajectory does not fit in memory, so it has to be deliberate."""
    cfg = _cfg(_system(tmp_path), "--sieve", "0")
    assert "sieve" not in _cluster_line(_script(cfg, monkeypatch))


def test_f944_diagnostics_are_written_next_to_the_data(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-silhouette",
               "--cluster-pop-vs-time", "--cluster-avgout")
    lig = _cluster_line(_script(cfg, monkeypatch))
    assert "sil analysis/data/clust_lig_sil" in lig
    assert "cpopvtime analysis/data/clust_lig_pop.dat" in lig
    assert "avgout analysis/clusters_lig/avg avgfmt pdb" in lig


# --------------------------------------------------------------------------- #
# The run has to SAY which clustering produced its tables                      #
# --------------------------------------------------------------------------- #
def test_f940_the_settings_of_the_run_are_recorded(tmp_path):
    """Same reason as the `natcontacts` block of summary.json: without the
    algorithm, the metric and the parameters a population of clusters cannot
    be reproduced or cited."""
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "dbscan",
               "--cluster-minpoints", "4", "--cluster-epsilon", "2.5")
    s = clustering.settings(cfg.cluster)
    assert s["algorithm"] == "dbscan" and s["metric"] == "rms"
    assert s["minpoints"] == 4 and s["epsilon"] == 2.5
    assert s["sieve"] == 10 and s["fit"]["ligand"] == "nofit"
    # dbscan has no cluster count and no linkage: they must not be invented
    assert "clusters" not in s and "linkage" not in s


def test_f940_the_default_settings_say_hieragglo_and_averagelinkage(tmp_path):
    s = clustering.settings(_cfg(_system(tmp_path)).cluster)
    assert s["algorithm"] == "hieragglo" and s["linkage"] == "averagelinkage"
    assert s["clusters"] == 5


def test_f940_methods_says_which_clustering_was_used():
    """`methods` wrote "binding-mode clustering" and nothing else: the same
    sentence for hieragglo with 5 clusters and for DBSCAN."""
    from molechestra.methods import _cluster_sentence
    s = {"algorithm": "dbscan", "metric": "srmsd", "mass_weighted": False,
         "sieve": 10, "minpoints": 4, "epsilon": 2.5,
         "fit": {"ligand": "nofit", "backbone": "fit"}}
    en = _cluster_sentence(s, es=False)
    assert "DBSCAN" in en and "Ester" in en
    assert "symmetry-corrected RMSD" in en
    assert "epsilon 2.5" in en and "minpoints 4" in en
    assert "nofit" in en and "1 frame in 10" in en
    es = _cluster_sentence(s, es=True)
    assert "DBSCAN" in es and "simetria" in es


def test_f940_methods_names_every_algorithm_in_both_languages():
    from molechestra.methods import CLUSTER_METRICS, CLUSTER_NAMES
    assert set(CLUSTER_NAMES) == set(clustering.ALGORITHMS)
    assert set(CLUSTER_METRICS) == set(clustering.METRICS)
    for pair in list(CLUSTER_NAMES.values()) + list(CLUSTER_METRICS.values()):
        assert len(pair) == 2 and all(pair)


# --------------------------------------------------------------------------- #
# F945-F949: what the scientific review of 2026-12-30 found                    #
# --------------------------------------------------------------------------- #
def _no_lig(tmp_path):
    return _system(tmp_path, ("ALA",) * 4 + ("NDP", "WAT"))


def test_f945_dme_on_the_ligand_needs_an_explicit_fit(tmp_path):
    """Measured with cpptraj V7.6.2 on three frames where frame 3 is frame 1
    translated 8 A: `rms nofit` gives AvgCDist 7.950 and `dme` gives 0.000.
    DME only sees intramolecular distances, so it CANNOT answer "where is the
    molecule in the pocket" - which is what the ligand clustering is for."""
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--cluster-metric", "dme")
    msg = str(e.value)
    assert "dme" in msg and "--cluster-fit fit" in msg


def test_f945_dme_is_fine_for_the_backbone_on_its_own(tmp_path, monkeypatch):
    """There the question IS the conformation, and DME answers it."""
    cfg = _cfg(_no_lig(tmp_path), "--no-ligand", "--cluster-backbone",
               "--cluster-metric", "dme")
    assert "dme hieragglo" in _cluster_line(_script(cfg, monkeypatch), "CBB")


def test_f945_the_script_does_not_promise_a_position_it_cannot_measure(
        tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--cluster-metric", "dme",
               "--cluster-fit", "fit")
    s = _script(cfg, monkeypatch)
    assert "position in the site" not in s
    assert "conformation" in s


def test_f945_the_settings_report_the_effective_fit(tmp_path):
    """`fit: nofit` was written from the flag, not from what cpptraj got: for
    dme and qrmsd nothing was emitted and the clustering was fitted anyway."""
    plain = clustering.settings(_cfg(_system(tmp_path)).cluster)
    assert plain["fit"]["ligand"] == "nofit"
    cfg = _cfg(_system(tmp_path / "b"), "--cluster-metric", "dme",
               "--cluster-fit", "fit")
    s = clustering.settings(cfg.cluster)
    assert s["fit"]["ligand"] != "nofit"
    assert "rotation" in s["fit"]["ligand"] or "invariant" in s["fit"]["ligand"]


def test_f945_methods_does_not_claim_a_position_with_dme():
    from molechestra.methods import _cluster_sentence
    s = {"algorithm": "hieragglo", "metric": "dme", "mass_weighted": False,
         "sieve": 10, "clusters": 5, "linkage": "averagelinkage",
         "fit": {"ligand": "invariant to rotation and translation (DME)",
                 "backbone": "fit"}}
    for es in (False, True):
        txt = _cluster_sentence(s, es)
        assert "POSITION" not in txt and "POSICION" not in txt


def test_f946_a_kdist_run_says_it_clustered_nothing(tmp_path):
    """The pass writes the K-dist plot and nothing else, so `summary.json`
    and the methods section must not report a DBSCAN that never ran."""
    from molechestra.methods import _cluster_sentence
    cfg = _cfg(_system(tmp_path), "--cluster-algorithm", "dbscan",
               "--cluster-kdist", "4")
    s = clustering.settings(cfg.cluster)
    assert s["clustered"] is False
    txt = _cluster_sentence(s, es=False)
    assert "K-dist" in txt and "no clustering" in txt.lower()
    assert "sieving 1 frame in 10" not in txt
    assert "K-dist" in _cluster_sentence(s, es=True)


def test_f947_the_noise_frames_are_read(tmp_path):
    """DBSCAN leaves frames out of every cluster (-1 in clust_*.dat). Measured
    on cpptraj V7.6.2: 8 frames, one cluster of 5, `Frac` 0.625, and the info
    file carries `#Number_of_noise_frames: 3`. Without reading it the report
    shows fractions that do not add up to 1 and says nothing."""
    from molechestra.analysis.summary import _cluster_noise
    f = tmp_path / "clust_lig_info.dat"
    f.write_text("#Clustering: 1 clusters 8 frames\n"
                 "#Cluster 0 5 frames\n"
                 "#NOISE_FRAMES: 6 7 8\n"
                 "#Number_of_noise_frames: 3\n")
    assert _cluster_noise(f) == 3
    assert _cluster_noise(tmp_path / "nope.dat") is None
    f.write_text("#Clustering: 2 clusters\n")
    assert _cluster_noise(f) == 0


def test_f947_the_report_says_the_table_is_not_the_whole_trajectory():
    from molechestra.analysis.report import _noise_note
    noisy = {"clusters_noise": {"clusters_lig": 3}}
    note = _noise_note(noisy, "clusters_lig", 2)
    assert note and "3" in note[0] and "noise" in note[0]
    # nothing to say: hieragglo/kmeans leave no frame out, and with no table
    # there is nothing for the note to qualify
    assert _noise_note({"clusters_noise": {"clusters_lig": 0}},
                       "clusters_lig", 2) == []
    assert _noise_note({}, "clusters_lig", 2) == []
    assert _noise_note(noisy, "clusters_lig", 0) == []


def test_f948_a_mask_with_spaces_aborts(tmp_path):
    """cpptraj splits the command on blanks: ':6 & !@H=' is not one mask, and
    a loose '!@H=' means every heavy atom of the SYSTEM."""
    with pytest.raises(PreflightError, match="--cluster-mask"):
        _cfg(_system(tmp_path), "--cluster-mask", ":6 & !@H=")


def test_f948_an_empty_backbone_mask_aborts(tmp_path):
    """Without a mask cpptraj clusters ALL atoms, writing it into
    clust_bb*: the 'backbone clustering' would be the whole system."""
    with pytest.raises(PreflightError, match="--cluster-bb-mask"):
        _cfg(_system(tmp_path), "--cluster-backbone", "--cluster-bb-mask",
             "   ")


def test_f949_a_negative_distance_aborts(tmp_path):
    """A negative epsilon meets the hieragglo stopping criterion at the first
    step, and with an epsilon the default `clusters N` is not emitted: the
    run comes out degenerate with nothing to catch it."""
    with pytest.raises(PreflightError, match="--cluster-epsilon"):
        _cfg(_system(tmp_path), "--cluster-epsilon", "-1.5")
    with pytest.raises(PreflightError, match="--cluster-repsilon"):
        _cfg(_system(tmp_path / "b"), "--cluster-sieve-restore",
             "sievetoframe", "--cluster-repsilon", "-2")


def test_f949_a_ligand_mask_without_a_ligand_aborts(tmp_path):
    with pytest.raises(PreflightError, match="--cluster-mask"):
        _cfg(_no_lig(tmp_path), "--no-ligand", "--cluster-backbone",
             "--cluster-mask", ":6&!@H=")


def test_f949_the_sieve_of_the_summary_is_always_a_number(tmp_path):
    assert clustering.settings(_cfg(_system(tmp_path)).cluster)["sieve"] == 10
    s = clustering.settings(_cfg(_system(tmp_path / "b"),
                                 "--sieve", "0").cluster)
    assert s["sieve"] == 0


# --------------------------------------------------------------------------- #
# One source of truth: the table and the console must not drift apart          #
# --------------------------------------------------------------------------- #
def test_f940_every_console_flag_is_in_the_table():
    """CLAUDE.md: one source of truth. Every `--cluster-*` option of the CLI
    has to be declared in `clustering.OPTIONS` (that is what validates it and
    what renders it), and every option of the table has to have a flag."""
    parser = cli.build_parser()
    flags = set()
    for act in parser._subparsers._group_actions[0].choices[
            "analyze"]._actions:
        flags.update(f for f in act.option_strings
                     if f.startswith("--cluster"))
    flags.discard("--cluster-backbone")       # it chooses WHAT is clustered
    declared = {o.flag for o in clustering.OPTIONS}
    assert flags - declared == set(), "flags that the table does not know"
    assert declared - flags - {"--clusters", "--sieve"} == set()


def test_f940_every_option_of_the_table_names_a_real_algorithm():
    for o in clustering.OPTIONS:
        assert set(o.algorithms) <= set(clustering.ALGORITHMS), o.flag
        assert set(o.required_for) <= set(o.algorithms), o.flag
        assert o.doc, f"{o.flag} without a description"


def test_f940_the_table_cites_the_cpptraj_manual():
    """CLAUDE.md: every new value carries its source. F925: the source is
    read from a declared constant, not from the text of the .py."""
    src = clustering.SOURCES
    assert any("V7.6.2" in s for s in src), "the version that runs"
    assert any("37.12.5" in s for s in src), "the section of the manual"
