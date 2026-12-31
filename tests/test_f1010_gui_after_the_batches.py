"""F1010-F1016: the window after the five batches of 2026-12-30.

The flags appear in the window on their own (it is generated from the
parser), but the window did not know what they depend on: it offered the
three `--gpu-screen` options in every subcommand, every analysis option
whatever `--analyses` said, and it repeated the clustering table of
`analysis/clustering.py` by hand instead of reading it.
"""
from __future__ import annotations

import pytest

from molechestra import gui
from molechestra.analysis import clustering
from molechestra.cli import build_parser


@pytest.fixture(scope="module")
def parser():
    return build_parser()


def _values(cs):
    return {c.dest: c.initial for c in cs}


# --------------------------------------------------------------------------- #
# F1010: the three GPU screening options were offered everywhere               #
# --------------------------------------------------------------------------- #
def test_f1010_the_batch_options_are_greyed_where_nothing_reads_them(parser):
    """`--gpu-batch-size`/`--gpu-mem-limit` are read by `gpuscreen.plan/run`,
    which only `batch_cmd` calls: in any other subcommand they do nothing."""
    for sub in ("all", "run", "dock", "analyze"):
        cs = gui.fields(parser, sub)
        v = dict(_values(cs), dock_engine="vina-gpu", gpu_screen=True)
        act = gui.active(cs, v, sub)
        assert not act["gpu_batch_size"], sub
        assert not act["gpu_mem_limit"], sub
        assert "--gpu-batch-size" not in gui.argv_of(
            sub, cs, dict(v, gpu_batch_size="50"))


def test_f1010_in_batch_they_need_the_grouped_pass(parser):
    cs = gui.fields(parser, "batch")
    v = dict(_values(cs), dock_engine="vina-gpu")
    assert not gui.active(cs, v, "batch")["gpu_batch_size"]   # --gpu-screen off
    v["gpu_screen"] = True
    assert gui.active(cs, v, "batch")["gpu_batch_size"]
    assert gui.active(cs, v, "batch")["gpu_mem_limit"]


def test_f1010_gpu_screen_needs_the_gpu_engine(parser):
    """`gpuscreen.check_flags` aborts with any engine that is not the GPU
    one."""
    cs = gui.fields(parser, "batch")
    v = dict(_values(cs), dock_engine="vina-cpu")
    assert not gui.active(cs, v, "batch")["gpu_screen"]
    v["dock_engine"] = "vina-gpu"
    assert gui.active(cs, v, "batch")["gpu_screen"]


def test_f1011_gpu_screen_does_not_apply_to_a_matrix_of_proteins(parser):
    """F964: `batch --proteins-file ... --gpu-screen` aborts (every protein is
    another receptor), so the window does not build that command."""
    cs = gui.fields(parser, "batch")
    v = dict(_values(cs), dock_engine="vina-gpu", gpu_screen=True,
             proteins_file="proteins.tsv")
    assert not gui.active(cs, v, "batch")["gpu_screen"]
    assert "gpu_screen" in gui.reasons(cs, v, "batch")
    assert "--gpu-screen" not in gui.argv_of("batch", cs, v)
    # and what hangs off it goes with it: --gpu-batch-size alone does nothing
    assert not gui.active(cs, v, "batch")["gpu_batch_size"]
    assert "--gpu-batch-size" not in gui.argv_of(
        "batch", cs, dict(v, gpu_batch_size="50"))


def test_f1010_what_hangs_off_a_greyed_option_is_greyed_too(parser):
    """`config._extra_reference` refuses `--extra-ref-mask` without
    `--extra-ref`, and with --analyses rmsf the reference itself does not
    apply: the window must not build that command."""
    cs = gui.fields(parser, "analyze")
    v = dict(_values(cs), extra_ref="xtal.pdb", extra_ref_mask="@CA")
    assert gui.active(cs, v, "analyze")["extra_ref_mask"]
    v["analyses"] = "rmsf"
    assert not gui.active(cs, v, "analyze")["extra_ref"]
    assert not gui.active(cs, v, "analyze")["extra_ref_mask"]
    assert gui.argv_of("analyze", cs, v) == ["analyze", "--analyses", "rmsf"]


# --------------------------------------------------------------------------- #
# F1012: an analysis option only means something if that analysis runs         #
# --------------------------------------------------------------------------- #
#: (dest, --analyses that leaves it doing nothing, --analyses that uses it)
ANALYSIS_CASES = [
    ("clusters", "rmsd", "cluster"),
    ("sieve", "rmsd", "cluster"),
    ("cluster_algorithm", "rmsd", "cluster"),
    ("cluster_metric", "rmsd,rmsf", "rmsd,cluster"),
    ("rmsf_mask", "rmsd", "rmsf"),
    ("pca_mask", "rmsd", "pca"),
    ("pca_modes", "rmsd", "pca"),
    ("rmsd_atoms", "rmsf", "rmsd"),
    ("rmsd_ref", "rmsf", "rmsd"),
    ("extra_ref", "rmsf", "rmsd"),
    ("contact_atoms", "rmsd", "contacts"),
    ("igb", "rmsd", "mmgbsa"),
    ("saltcon", "rmsd", "mmgbsa"),
    ("mmgbsa_interval", "all", "all,mmgbsa"),
    ("mmgbsa_decomp", "all", "all,mmgbsa"),
    ("fit_mask", "dist,hbonds", "rmsd"),
    ("no_fit_mass", "dist,hbonds", "rmsd"),
]


@pytest.mark.parametrize("dest,off,on", ANALYSIS_CASES)
def test_f1012_an_analysis_option_needs_its_analysis(parser, dest, off, on):
    cs = gui.fields(parser, "analyze")
    v = dict(_values(cs), analyses=off)
    assert not gui.active(cs, v)[dest], f"{dest} with --analyses {off}"
    assert dest in gui.reasons(cs, v)
    v = dict(_values(cs), analyses=on)
    assert gui.active(cs, v)[dest], f"{dest} with --analyses {on}"


def test_f1012_the_default_runs_everything_but_the_extras(parser):
    """With no `--analyses` nothing of 'all' is greyed out; MM/GBSA, which is
    outside 'all', is."""
    cs = gui.fields(parser, "analyze")
    v = _values(cs)
    act = gui.active(cs, v)
    for dest in ("clusters", "rmsf_mask", "pca_modes", "rmsd_ref",
                 "contact_atoms"):
        assert act[dest], dest
    assert not act["igb"]


def test_f1012_the_new_fields_open_with_the_programs_default(parser):
    """Their help says "'start' (default, ...)", which `default_from_help`
    cannot read, so they opened empty. The value comes from the module that
    applies it, and showing it changes nothing: untouched, it is not passed."""
    from molechestra.analysis import clustering as cl
    from molechestra.analysis import imaging
    from molechestra.analysis.config import DEFAULT_RMSD_REF

    cs = gui.fields(parser, "analyze")
    shown = {c.dest: c.initial for c in cs}
    assert shown["cluster_metric"] == cl.DEFAULT_METRIC
    assert shown["cluster_linkage"] == cl.DEFAULT_LINKAGE
    assert shown["cluster_algorithm"] == cl.DEFAULT_ALGORITHM
    assert shown["cluster_fit"] == "auto"
    assert shown["autoimage_anchor"] == imaging.AUTO
    assert shown["rmsd_ref"] == DEFAULT_RMSD_REF
    assert gui.argv_of("analyze", cs, shown) == ["analyze"]


def test_f1012_the_natcontacts_parameters_need_the_groups(parser):
    """`config._natcontacts_cfg` returns before reading them when there are no
    `--nc-groups`, and giving the groups is what ASKS for the analysis."""
    cs = gui.fields(parser, "analyze")
    v = dict(_values(cs), analyses="natcontacts")
    assert not gui.active(cs, v)["nc_distance"]
    v["nc_groups"] = "1-76"
    assert gui.active(cs, v)["nc_distance"]
    assert gui.active(cs, v)["nc_resoffset"]


# --------------------------------------------------------------------------- #
# F1013: the clustering rules are READ from the cpptraj table                  #
# --------------------------------------------------------------------------- #
def test_f1013_every_per_algorithm_option_follows_the_table(parser):
    """`clustering.OPTIONS[].algorithms` is the single source of truth for
    which parameters each method takes (`_check_belongs` aborts on the rest):
    the window reads that table instead of repeating it."""
    cs = gui.fields(parser, "analyze")
    every = set(clustering.ALGORITHMS)
    # the other rules of those same options, satisfied, so that what is being
    # measured here is only the one of the table
    base = dict(_values(cs), cluster_randompoint=True,
                cluster_choosepoints="manual")
    for o in clustering.OPTIONS:
        if set(o.algorithms) == every:
            continue
        for alg in clustering.ALGORITHMS:
            v = dict(base, cluster_algorithm=alg)
            got = gui.active(cs, v, "analyze")[o.dest]
            assert got == (alg in o.algorithms), (o.dest, alg)


def test_f1013_mass_follows_the_metrics_that_take_it(parser):
    """F942: cpptraj documents `mass` only for rms, srmsd and qrmsd."""
    cs = gui.fields(parser, "analyze")
    for metric in clustering.METRICS:
        v = dict(_values(cs), cluster_metric=metric)
        assert gui.active(cs, v)["cluster_mass"] == (
            metric in clustering.METRICS_WITH_MASS), metric


def test_f1013_what_puts_the_sieved_frames_back_needs_a_sieve(parser):
    cs = gui.fields(parser, "analyze")
    v = dict(_values(cs), sieve="0")
    act = gui.active(cs, v)
    assert not act["cluster_sieve_random"]
    assert not act["cluster_sieve_restore"]
    v["sieve"] = "10"
    assert gui.active(cs, v)["cluster_sieve_random"]


# --------------------------------------------------------------------------- #
# F1014: the window asks the MODULES, it does not re-validate                  #
# --------------------------------------------------------------------------- #
CROSS = [
    # clustering.build -> _check_required (dbscan needs minpoints + epsilon)
    ({"cluster_algorithm": "dbscan"}, "--cluster-minpoints"),
    # clustering._check_metric (F942)
    ({"cluster_metric": "dme", "cluster_fit": "nofit"}, "--cluster-fit"),
    # solvent.build (F990)
    ({"keep_water": "0"}, "--keep-water"),
    # imaging.build -> _check_mask_shape (F948/F992)
    ({"autoimage_anchor": ":5 :6"}, "--autoimage-anchor"),
    # masks.resolve (F993): a suffix, not a whole mask
    ({"fit_mask": ":5@CA"}, "--fit-mask"),
    # config._build_cfg (F1001.3)
    ({"stride": "0"}, "--stride"),
]


@pytest.mark.parametrize("change,flag", CROSS)
def test_f1014_the_aborts_of_analyze_are_shown_before_running(parser, change,
                                                              flag):
    cs = gui.fields(parser, "analyze")
    v = dict(_values(cs), **change)
    errors = gui.cross_errors(cs, v, "analyze")
    assert any(flag in e for e in errors), (change, errors)
    assert not any(flag in e for e in gui.cross_errors(cs, _values(cs),
                                                       "analyze"))


def test_f1015_keeping_the_water_with_mmgbsa_is_said_before_the_run(parser):
    """F990 guard (a): the kept waters would go into the receptor of
    `ante-MMPBSA.py` and the solvation would be counted twice."""
    cs = gui.fields(parser, "analyze")
    v = dict(_values(cs), analyses="all,mmgbsa", keep_water="all")
    assert any("--keep-water" in e and "mmgbsa" in e
               for e in gui.cross_errors(cs, v, "analyze"))
    v["keep_water"] = ""
    assert not any("--keep-water" in e
                   for e in gui.cross_errors(cs, v, "analyze"))


def test_f1016_natcontacts_without_a_cut_off_is_said_before_the_run(parser):
    """`config._natcontacts_cfg`: molechestra sets no default cut-off."""
    cs = gui.fields(parser, "analyze")
    v = dict(_values(cs), nc_groups="1-76")
    assert any("--nc-distance" in e for e in gui.cross_errors(cs, v, "analyze"))
    v["nc_distance"] = "4.5"
    assert not any("--nc-distance" in e
                   for e in gui.cross_errors(cs, v, "analyze"))


def test_f1014_a_half_typed_value_does_not_break_the_window(parser):
    """The window is refreshed on every keystroke: a value the field itself
    already marks as wrong must not make cross_errors raise."""
    cs = gui.fields(parser, "analyze")
    for change in ({"analyses": "rms"}, {"stride": "x"},
                   {"keep_water": "wa"}, {"cluster_epsilon": ","}):
        v = dict(_values(cs), **change)
        gui.cross_errors(cs, v, "analyze")      # does not raise
        gui.active(cs, v)
        gui.argv_of("analyze", cs, v)


# --------------------------------------------------------------------------- #
# F1017: 'analyze' is not one list of 87 options                               #
# --------------------------------------------------------------------------- #
def test_f1017_the_analyze_window_has_sections(parser):
    """The 78 options of its own used to be ONE list under 'Essentials'."""
    cs = gui.fields(parser, "analyze")
    sections = gui.tabs("analyze", cs)
    titles = [t for t, _ in sections]
    own = [(t, m) for t, m in sections if any(c.own for c in m)]
    assert len(own) >= 6, titles
    assert max(len(m) for _t, m in own) <= 35, [(t, len(m)) for t, m in own]
    # and they come first, right after Essentials: in the parser the common
    # options are added before them
    assert titles[0] == "Essentials"
    assert titles[1:1 + len(own)] == [t for t, _m in own], titles
    assert any("lustering" in t for t in titles), titles
    # every option is still reachable, exactly once
    everywhere = [c.dest for _t, m in sections for c in m]
    assert sorted(everywhere) == sorted({c.dest for c in cs})
