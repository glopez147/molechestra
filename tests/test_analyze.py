"""Tests for the post-MD analysis (molechestra/s12_analyze.py).

What is protected:
  * that the cpptraj masks are DERIVED from the prmtop and not hand-written
    (that is what makes it work the same on a monomer, a dimer or with
    several copies of the cofactor);
  * that each analysis can be requested alone or all at once;
  * that a cpptraj error does NOT pass as success (cpptraj returns 0 anyway);
  * that the .dat files are read in Python and not with awk (the locale
    truncates decimals);
  * that 'analyze' stays OUT of the 'all' chain.

cpptraj is not run: that is the job of the acceptance test on the GPU station.
Here we test the topology mapping, the mask building and the summary.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from molechestra.errors import PreflightError, StageError
from molechestra.s12_analyze import (
    ANALYSES,
    _check_cpptraj_log,
    _mask,
    _series,
    _stats,
    map_topology,
    parse_reactive_pairs,
    read_prmtop_residues,
)


# --------------------------------------------------------------------------- #
# Helper: a minimal prmtop with only the RESIDUE_LABEL block                   #
# --------------------------------------------------------------------------- #
def _prmtop(tmp_path, resnames, name="sys.prmtop"):
    p = tmp_path / name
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


# --------------------------------------------------------------------------- #
# Reading the prmtop                                                           #
# --------------------------------------------------------------------------- #
def test_reads_the_resnames_from_the_prmtop(tmp_path):
    resn = ["ALA", "GLY", "HIE", "NDP", "LIG", "WAT", "Na+", "Cl-"]
    assert read_prmtop_residues(_prmtop(tmp_path, resn)) == resn


def test_reads_a_prmtop_with_many_residues(tmp_path):
    """The block is written in rows of 20 fields of 4 characters."""
    resn = ["ALA"] * 57 + ["LIG"] + ["WAT"] * 3
    assert read_prmtop_residues(_prmtop(tmp_path, resn)) == resn


def test_aborts_if_the_prmtop_has_no_residue_label(tmp_path):
    p = tmp_path / "bad.prmtop"
    p.write_text("%FLAG TITLE\n%FORMAT(20a4)\nnothing\n")
    with pytest.raises(StageError, match="RESIDUE_LABEL"):
        map_topology(p, lig_resname="LIG", cof_resname=None)


# --------------------------------------------------------------------------- #
# Topology mapping -> masks                                                    #
# --------------------------------------------------------------------------- #
def test_derives_the_masks_of_a_typical_system(tmp_path):
    resn = (["ALA"] * 10 + ["HIE"] + ["GLY"] * 9      # 1-20 protein
            + ["FAD"]                                  # 21 cofactor
            + ["LIG"]                                  # 22 ligand
            + ["WAT"] * 5 + ["Na+", "Cl-"])            # solvent
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname="FAD")
    assert tm.mask_protein == ":1-20"
    assert tm.mask_cofactor == ":21"
    assert tm.mask_ligand == ":22"
    assert tm.mask_solute == ":1-22"
    assert set(tm.mask_strip.lstrip(":").split(",")) == {"WAT", "Na+", "Cl-"}


def test_recognises_protonation_variants_as_protein(tmp_path):
    """HID/HIE/HIP/ASH/GLH/LYN/CYM/CYX are protein, not odd HETATMs."""
    resn = ["HID", "HIE", "HIP", "ASH", "GLH", "LYN", "CYM", "CYX",
            "LIG", "WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname=None)
    assert tm.mask_protein == ":1-8"
    assert len(tm.protein) == 8


def test_detects_two_chains_for_per_chain_rmsd(tmp_path):
    resn = ["ALA"] * 5 + ["LIG"] + ["ALA"] * 5 + ["WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname=None)
    assert tm.chains == [(1, 5), (7, 11)]
    assert tm.mask_protein == ":1-5,7-11"


def test_counts_several_copies_of_the_cofactor(tmp_path):
    """5G6R is a dimer with two NADPH."""
    resn = ["ALA"] * 4 + ["NDP", "NDP", "LIG"] + ["WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname="NDP")
    assert tm.cofactor == [5, 6]
    assert tm.mask_cofactor == ":5-6"


def test_counts_several_copies_of_the_ligand(tmp_path):
    resn = ["ALA"] * 4 + ["LIG", "LIG"] + ["WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname=None)
    assert tm.ligand == [5, 6]


def test_aborts_if_the_ligand_is_not_found(tmp_path):
    """And it says which non-standard resnames ARE there, which is the useful
    part."""
    pt = _prmtop(tmp_path, ["ALA"] * 5 + ["XYZ"] + ["WAT"])
    with pytest.raises(StageError, match="XYZ"):
        map_topology(pt, lig_resname="LIG", cof_resname=None)


def test_aborts_if_there_is_no_protein(tmp_path):
    pt = _prmtop(tmp_path, ["LIG", "WAT", "WAT"])
    with pytest.raises(StageError, match="protein"):
        map_topology(pt, lig_resname="LIG", cof_resname=None)


def test_structural_metal_is_not_stripped_with_the_solvent(tmp_path):
    """F120: the Zn of 1CA2 comes before the solvent (it comes from
    complex.pdb), so ntwprt keeps it in the trajectory. analyze stripped it by
    resname and the stripped prmtop ended up with one atom fewer than the .nc
    (4041 vs 4042)."""
    resn = (["ALA"] * 4 + ["LIG", "ZN"]
            + ["WAT"] * 3 + ["Na+", "Cl-"])
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname=None)
    assert tm.others == {"ZN": [6]}
    assert "ZN" not in tm.mask_strip
    assert tm.mask_solute == ":1-6"


def test_crystal_ion_with_a_salt_name_follows_the_ntwprt_cut(tmp_path):
    """A Na+ before the water is already BULK_SOLVENT for ntwprt (it is not in
    the trajectory): analyze has to strip it too, or the mismatch returns."""
    from molechestra.s11_mdinputs import BULK_SOLVENT
    assert "ZN" not in BULK_SOLVENT and "CA" not in BULK_SOLVENT
    resn = ["ALA"] * 4 + ["LIG", "Na+"] + ["WAT"] * 3 + ["Cl-"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname=None)
    assert tm.others == {}
    assert tm.mask_solute == ":1-5"


def test_unknown_het_groups_go_to_others_not_to_the_solvent(tmp_path):
    """A prosthetic group that is neither protein nor solvent has to stay
    visible, not silently thrown away with the water."""
    resn = ["ALA"] * 4 + ["LIG", "HEM"] + ["WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname=None)
    assert tm.others == {"HEM": [6]}
    assert "HEM" not in tm.mask_strip          # NOT stripped
    assert ":1-6" == tm.mask_solute            # part of the solute


def test_describe_summarises_the_topology(tmp_path):
    resn = ["ALA"] * 4 + ["NDP", "LIG"] + ["WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname="NDP")
    d = tm.describe()
    assert "protein" in d and "NDP" in d and "LIG" in d


# --------------------------------------------------------------------------- #
# Compact masks                                                                #
# --------------------------------------------------------------------------- #
def test_mask_compacts_the_ranges():
    assert _mask([1, 2, 3, 7, 8, 12]) == ":1-3,7-8,12"
    assert _mask([5]) == ":5"
    assert _mask([]) == ""
    assert _mask([3, 1, 2]) == ":1-3"          # sorts
    assert _mask([1, 1, 2]) == ":1-2"          # deduplicates


# --------------------------------------------------------------------------- #
# Which analyses exist                                                         #
# --------------------------------------------------------------------------- #
def test_all_requested_analyses_are_present():
    """RMSD (receptor/ligand/complex), RMSF, PCA, ligand clustering and
    reactive distance."""
    for a in ("rmsd", "rmsf", "pca", "cluster", "dist"):
        assert a in ANALYSES


def test_analyze_is_not_in_the_all_chain():
    """It runs separately: once the MD has finished."""
    from molechestra import STAGES
    assert "analyze" not in STAGES


def test_one_or_all_analyses_can_be_requested():
    from molechestra.cli import build_parser
    p = build_parser()
    assert p.parse_args(["analyze", "-o", "w", "--analyses",
                         "rmsf"]).analyses == "rmsf"
    assert p.parse_args(["analyze", "-o", "w"]).analyses is None   # = all


# --------------------------------------------------------------------------- #
# Reactive distance                                                            #
# --------------------------------------------------------------------------- #
def test_translates_resnames_to_residue_numbers(tmp_path):
    resn = ["ALA"] * 4 + ["FAD", "LIG", "WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname="FAD")
    pairs = parse_reactive_pairs("FAD@N5:LIG@C7", tm)
    assert len(pairs) == 1
    _name, m1, m2 = pairs[0]
    assert (m1, m2) == (":5@N5", ":6@C7")


def test_expands_the_pair_to_all_copies(tmp_path):
    """5G6R: two NADPH and one substrate -> two distances."""
    resn = ["ALA"] * 4 + ["NDP", "NDP", "LIG", "WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname="NDP")
    pairs = parse_reactive_pairs("NDP@C4N:LIG@C1", tm)
    assert {(m1, m2) for _n, m1, m2 in pairs} == {(":5@C4N", ":7@C1"),
                                                  (":6@C4N", ":7@C1")}
    assert len({n for n, _a, _b in pairs}) == 2      # distinct names


def test_accepts_direct_residue_numbers(tmp_path):
    """Useful for a system whose resnames are unknown, or to target a specific
    copy of the cofactor."""
    resn = ["ALA"] * 4 + ["FAD", "LIG", "WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname="FAD")
    pairs = parse_reactive_pairs("5@N5:6@C7", tm)
    assert pairs[0][1:] == (":5@N5", ":6@C7")


def test_aborts_with_a_nonexistent_resname(tmp_path):
    tm = map_topology(_prmtop(tmp_path, ["ALA"] * 4 + ["LIG", "WAT"]),
                      lig_resname="LIG", cof_resname=None)
    with pytest.raises(PreflightError, match="ZZZ"):
        parse_reactive_pairs("ZZZ@N5:LIG@C7", tm)


def test_aborts_if_the_atom_is_missing(tmp_path):
    tm = map_topology(_prmtop(tmp_path, ["ALA"] * 4 + ["LIG", "WAT"]),
                      lig_resname="LIG", cof_resname=None)
    with pytest.raises(PreflightError, match="atom"):
        parse_reactive_pairs("LIG:LIG@C7", tm)


def test_aborts_with_a_bad_format(tmp_path):
    tm = map_topology(_prmtop(tmp_path, ["ALA"] * 4 + ["LIG", "WAT"]),
                      lig_resname="LIG", cof_resname=None)
    with pytest.raises(PreflightError, match="is invalid"):
        parse_reactive_pairs("LIG@C7", tm)


def test_productive_geometry_cutoff_is_4_angstrom():
    """The criterion used on 5G6R."""
    from molechestra.s12_analyze import NAC_CUTOFF
    assert NAC_CUTOFF == 4.0


# --------------------------------------------------------------------------- #
# A cpptraj error cannot pass as success                                       #
# --------------------------------------------------------------------------- #
def test_detects_a_silent_cpptraj_error(tmp_path):
    """cpptraj returns 0 even if an action fails: if nobody reads the log, a
    wrong mask leaves an empty .dat and the analysis 'finishes fine'."""
    log = tmp_path / "x.log"
    log.write_text("CPPTRAJ: Version V7.6.2\n"
                   "Error: Could not find atoms in mask :999@ZZ\n")
    with pytest.raises(StageError, match="mask"):
        _check_cpptraj_log(log, "02_rmsd_rep1")


def test_passes_a_healthy_log(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("CPPTRAJ: Version V7.6.2\n"
                   "TIME: Total execution time 1.0 seconds\n")
    _check_cpptraj_log(log, "ok")          # must not raise


def test_warns_about_an_empty_mask_without_aborting(tmp_path, caplog):
    import logging
    log = tmp_path / "x.log"
    log.write_text("Warning: Mask ':9@X' selects no atoms.\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "step")
    assert any("selects no atoms" in r.getMessage() for r in caplog.records)


def test_a_missing_log_does_not_break(tmp_path):
    _check_cpptraj_log(tmp_path / "missing.log", "x")


# --------------------------------------------------------------------------- #
# Reading the .dat files and summary                                           #
# --------------------------------------------------------------------------- #
def test_reads_the_dat_files_in_python_not_with_awk(tmp_path):
    """The machine's es_* locale makes awk truncate decimals: the parsing is
    done in Python on purpose (gotcha already seen on the GPU station)."""
    f = tmp_path / "rmsd.dat"
    f.write_text("#Frame       bb      ligando\n"
                 "       1   0.5000   1.2500\n"
                 "       2   0.7500   1.7500\n")
    s = _series(f)
    assert s["bb"] == [0.5, 0.75]
    assert s["ligando"] == [1.25, 1.75]


def test_a_missing_dat_gives_empty_series(tmp_path):
    assert _series(tmp_path / "no.dat") == {}


def test_ignores_garbage_lines(tmp_path):
    f = tmp_path / "x.dat"
    f.write_text("#Frame  bb\n1  1.0\nnon numeric garbage\n2  2.0\n\n")
    assert _series(f)["bb"] == [1.0, 2.0]


def test_stats_gives_what_is_reported():
    s = _stats([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4
    assert s["mean"] == 2.5
    assert s["min"] == 1.0 and s["max"] == 4.0
    assert s["final"] == 4.0
    assert s["sd"] > 0


def test_stats_of_an_empty_series_does_not_crash():
    assert _stats([]) == {}


def test_stats_gives_percentiles_so_as_not_to_depend_on_the_cutoff():
    """The distribution, not just the mean.

    With a pass/fail cutoff the conclusion depends on where the cutoff was
    put; percentiles show the tail that matters (what happened with the %NAC
    of 3ZDN, PROJECT.md 12.15 bis).
    """
    s = _stats([float(i) for i in range(1, 101)])
    # linear interpolation, like numpy.percentile by default
    assert s["p5"] == 5.95
    assert s["p25"] == 25.75
    assert s["p50"] == 50.5
    assert s["p75"] == 75.25
    assert s["p95"] == 95.05
    # p50 is the interpolated median; "median" is still the old one
    assert "median" in s


def test_stats_percentiles_with_a_single_value():
    s = _stats([3.0])
    assert s["p5"] == s["p50"] == s["p95"] == 3.0


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def test_cli_accepts_all_options():
    from molechestra.cli import build_parser
    a = build_parser().parse_args([
        "analyze", "-o", "systems/X", "--analyses", "rmsd,rmsf,pca",
        "--stride", "5", "--ref", "first", "--reactive-pair", "FAD@N5:LIG@C7",
        "--nac-cutoff", "3.5", "--clusters", "8", "--pca-modes", "4",
        "--cluster-backbone", "--sieve", "20", "--cpptraj", "cpptraj.OMP",
        "--analysis-dir", "ana", "--start-frame", "100", "--stop-frame",
        "5000"])
    assert a.analyses == "rmsd,rmsf,pca"
    assert a.stride == 5 and a.ref == "first"
    assert a.reactive_pair == "FAD@N5:LIG@C7"
    assert a.nac_cutoff == 3.5 and a.clusters == 8 and a.pca_modes == 4
    assert a.cluster_backbone is True and a.sieve == 20
    assert a.cpptraj == "cpptraj.OMP" and a.analysis_dir == "ana"
    assert a.start_frame == 100 and a.stop_frame == "5000"


def test_cli_accepts_explicit_trajectories():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["analyze", "-o", "w", "--traj",
                                   "rep1/md.nc", "rep2/md.nc"])
    assert a.traj == ["rep1/md.nc", "rep2/md.nc"]


def test_analyze_needs_cpptraj_and_amberhome():
    from molechestra.preflight import AMBER_STAGES, STAGE_BINARIES
    assert "cpptraj" in STAGE_BINARIES["analyze"]
    assert "analyze" in AMBER_STAGES


# --------------------------------------------------------------------------- #
# PCA: the eigenvector file format is misleading                               #
# --------------------------------------------------------------------------- #
#: AMBER eigenvector file as written by 'diagmatrix out'.
#: It starts with a header + number of coordinates + the AVERAGE COORDINATES,
#: and the eigenvalues only appear after each '****'.
_EVECS = """ Eigenvector file: COVAR nmodes 3 width 11
 9 9
   50.75703   51.53955   52.90988   49.18154   49.02530   50.51279   46.05205
   49.62382   48.43192
 ****
    1    18.76193
    0.01886    0.03554    0.00518    0.01805    0.01453    0.01804    0.01634
    0.00642    0.01209
 ****
    2    18.15048
    0.02886    0.01554    0.00918    0.01105    0.01953    0.01204    0.01034
    0.00942    0.01709
 ****
    3    10.47460
    0.01186    0.02554    0.00218    0.01505    0.01153    0.01504    0.01334
    0.00342    0.01009
"""


def test_reads_the_eigenvalues_not_the_average_coordinates(tmp_path):
    """Real trap: taking the first numbers of the file returns the average
    coordinates (~50 A), not the eigenvalues."""
    from molechestra.s12_analyze import read_eigenvalues
    f = tmp_path / "ev.dat"
    f.write_text(_EVECS)
    ev = read_eigenvalues(f)
    assert ev == [18.76193, 18.15048, 10.4746]
    assert not any(v > 40 for v in ev)      # no average coordinates


def test_eigenvalues_from_a_missing_file(tmp_path):
    from molechestra.s12_analyze import read_eigenvalues
    assert read_eigenvalues(tmp_path / "no.dat") == []


def test_total_variance_is_the_sum_of_squared_rmsf(tmp_path):
    """Identity verified numerically against cpptraj: trace(covar) =
    sum(RMSF^2). It is what allows a correct % of variance when diagmatrix
    returns only a few eigenvalues."""
    from molechestra.s12_analyze import total_variance
    f = tmp_path / "af.dat"
    f.write_text("#Atom   AtomicFlx\n"
                 "     1     2.0000\n"
                 "     2     3.0000\n"
                 "     3     1.0000\n")
    assert total_variance(f) == pytest.approx(4.0 + 9.0 + 1.0)


def test_variance_percentage_is_normalised_by_the_total(tmp_path):
    """If it were normalised by the sum of the COMPUTED modes, 3 modes out of
    1434 would give almost 100 % explained variance, which is false."""
    from molechestra.s12_analyze import AnaCfg, TopoMap, _summarise_pca
    data = tmp_path / "data"
    data.mkdir()
    (data / "pca_autovalores.dat").write_text(_EVECS)
    # trace = 100 A^2 (sum of the computed eigenvalues = 47.4)
    (data / "pca_varianza.dat").write_text("#Atom AtomicFlx\n  1  10.0000\n")
    cfg = AnaCfg(work=tmp_path, outdir=tmp_path, prmtop=tmp_path / "p",
                 trajs=[], ref=None, analyses=["pca"], stride=1, start=1,
                 stop="last", topo=TopoMap(), cof_reactive=None,
                 lig_reactive=None, nac_cutoff=4.0, clusters=5, pca_modes=3,
                 cluster_bb=False, sieve=10, cpptraj="cpptraj", force=False)
    r = _summarise_pca(cfg)
    assert r["total_variance"] == 100.0
    assert r["modes"][0]["pct_variance"] == pytest.approx(18.76, abs=0.01)
    assert r["modes"][2]["pct_cumulative"] == pytest.approx(47.39, abs=0.01)
    # and it says how much variance the computed modes cover
    assert r["pct_covered_by_computed"] == pytest.approx(47.39,
                                                                 abs=0.01)


def test_more_eigenvalues_are_requested_than_reported():
    """Computing a few more is cheap and lets us say what fraction of the
    variance they cover."""
    from molechestra.s12_analyze import PCA_VECS
    assert PCA_VECS >= 20


# --------------------------------------------------------------------------- #
# Paths: the work dir is usually RELATIVE                                      #
# --------------------------------------------------------------------------- #
def _ctx_analyze(work, **extra):
    import argparse

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    base = {"output": str(work), "prmtop": None, "traj": None, "analysis_dir": None,
                "analyses": "rmsd", "stride": None, "start_frame": None,
                "stop_frame": None, "ref": "first", "lig_resname": None,
                "cof_resname": None, "no_cofactor": False, "cof_reactive": None,
                "lig_reactive": None, "center_atom": None, "reactive_pair": None,
                "nac_cutoff": None, "clusters": None, "sieve": None,
                "cluster_backbone": False, "pca_modes": None, "cpptraj": "cpptraj",
                "force": False, "resname": None, "cofactor_lib_resname": None,
                "cofactor_resname": None, "site_radius": None,
                "site_residues": None, "bootstrap": None, "igb": None, "saltcon": None,
                "mmgbsa_interval": None, "mmgbsa_decomp": False}
    base.update(extra)
    args = argparse.Namespace(**base)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def test_default_analysis_dir_does_not_duplicate_the_work_dir(tmp_path,
                                                            monkeypatch):
    """With a relative -o ('systems/X'), the default was built as
    'systems/X/systems/X/analysis'. It has to be 'systems/X/analysis'."""
    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")

    cfg = _build_cfg(_ctx_analyze(work))
    assert cfg.outdir == (tmp_path / "systems" / "X" / "analysis").resolve()
    assert "systems" not in str(cfg.outdir.relative_to(tmp_path / "systems"))


def test_a_relative_analysis_dir_hangs_from_the_work_dir(tmp_path,
                                                         monkeypatch):
    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")

    cfg = _build_cfg(_ctx_analyze(work, analysis_dir="other"))
    assert cfg.outdir == (tmp_path / "systems" / "X" / "other").resolve()


def test_an_absolute_analysis_dir_is_respected(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")

    outside = tmp_path / "outside"
    cfg = _build_cfg(_ctx_analyze(work, analysis_dir=str(outside)))
    assert cfg.outdir == outside


def test_aborts_with_a_useful_message_if_there_are_no_trajectories(tmp_path,
                                                           monkeypatch):
    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    work.mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    with pytest.raises(PreflightError, match="md.nc"):
        _build_cfg(_ctx_analyze(work))


def test_ignores_empty_trajectories(tmp_path, monkeypatch, caplog):
    import logging

    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    for r in ("rep1", "rep2"):
        (work / r).mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    (work / "rep2" / "md.nc").write_text("")          # empty
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        cfg = _build_cfg(_ctx_analyze(work))
    assert cfg.n_reps == 1
    assert any("is empty" in r.getMessage() for r in caplog.records)


def test_sorts_the_replicas_numerically(tmp_path, monkeypatch):
    """rep10 goes after rep9, not between rep1 and rep2."""
    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    for i in (1, 2, 9, 10):
        (work / f"rep{i}").mkdir(parents=True)
        (work / f"rep{i}" / "md.nc").write_text("x")
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    cfg = _build_cfg(_ctx_analyze(work))
    # cfg.trajs is a list of CHUNKS per replica (only one here)
    assert [g[0].parent.name for g in cfg.trajs] == ["rep1", "rep2", "rep9",
                                                     "rep10"]


def test_reactive_atoms_are_recovered_from_state_json(tmp_path,
                                                          monkeypatch):
    """It is what makes 'molechestra analyze -o systems/X' with no more arguments
    compute the correct reactive distance."""
    import json

    from molechestra.s12_analyze import _build_cfg, _reactive_pairs

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["FAD", "LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    (work / "state.json").write_text(json.dumps({
        "version": 1, "meta": {"cofactor_lib_resname": "FAD"},
        "stages": {"placepose": {"args": {"cof_reactive": "N5",
                                          "lig_reactive": "C7"}}}}))

    cfg = _build_cfg(_ctx_analyze(work))
    assert (cfg.cof_reactive, cfg.lig_reactive) == ("N5", "C7")
    pairs = _reactive_pairs(cfg)
    assert pairs[0][1:] == (":5@N5", ":6@C7")


def test_without_reactive_atoms_no_distance_is_invented(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg, _reactive_pairs

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["FAD", "LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    cfg = _build_cfg(_ctx_analyze(work, cof_resname="FAD"))
    assert _reactive_pairs(cfg) == []


def test_invalid_analysis_aborts(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    with pytest.raises(PreflightError, match="does not exist"):
        _build_cfg(_ctx_analyze(work, analyses="rmsd,nothing"))


def test_analyses_come_out_in_canonical_order(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg

    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, ["ALA"] * 4 + ["LIG", "WAT"], name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    cfg = _build_cfg(_ctx_analyze(work, analyses="pca,rmsd"))
    assert cfg.analyses == ["rmsd", "pca"]


# --------------------------------------------------------------------------- #
# Misleading cpptraj output formats                                            #
# --------------------------------------------------------------------------- #
def _cfg_min(tmp_path, resnames=("ALA",) * 4 + ("FAD", "LIG")):
    from molechestra.s12_analyze import AnaCfg, TopoMap
    topo = TopoMap(resnames=list(resnames), lig_resname="LIG",
                   cof_resname="FAD")
    return AnaCfg(work=tmp_path, outdir=tmp_path, prmtop=tmp_path / "p",
                  trajs=[], ref=None, analyses=[], stride=1, start=1,
                  stop="last", topo=topo, cof_reactive=None, lig_reactive=None,
                  nac_cutoff=4.0, clusters=5, pca_modes=3, cluster_bb=False,
                  sieve=10, cpptraj="cpptraj", force=False)


def test_hbond_occupancy_is_converted_to_percent(tmp_path):
    """cpptraj writes 'Frac' as a FRACTION from 0 to 1: without multiplying by
    100, a 94 % occupancy was reported as '0.94 %'."""
    from molechestra.s12_analyze import _top_hbonds
    f = tmp_path / "hb.dat"
    f.write_text(
        "#Acceptor            DonorH         Donor   Frames         Frac"
        "      AvgDist       AvgAng\n"
        "FAD_479@O2A       ARG_69@HE     ARG_69@NE     4724       0.9448"
        "       2.7310     161.1891\n"
        "FAD_479@O2P        CYS_42@H      CYS_42@N     4463       0.8926"
        "       2.8321     163.3578\n")
    hb = _top_hbonds(f)
    assert hb[0]["occupancy_pct"] == pytest.approx(94.48)
    assert hb[1]["occupancy_pct"] == pytest.approx(89.26)


def test_acceptor_and_donor_are_not_swapped(tmp_path):
    """In cpptraj's avgout the ACCEPTOR comes first, not the donor."""
    from molechestra.s12_analyze import _top_hbonds
    f = tmp_path / "hb.dat"
    f.write_text(
        "#Acceptor            DonorH         Donor   Frames         Frac"
        "      AvgDist       AvgAng\n"
        "FAD_479@O2A       ARG_69@HE     ARG_69@NE     4724       0.9448"
        "       2.7310     161.1891\n")
    h = _top_hbonds(f)[0]
    assert h["acceptor"] == "FAD_479@O2A"
    assert h["donor"] == "ARG_69@NE"
    assert h["donor_H"] == "ARG_69@HE"
    assert h["mean_dist"] == pytest.approx(2.731)


def test_contacts_carry_the_residue_name(tmp_path):
    """A table of '480 - 206' says nothing: it has to be translated with the
    prmtop."""
    from molechestra.s12_analyze import _top_contacts
    f = tmp_path / "c.dat"
    f.write_text("#Res1       #Res2  TotalFrac   Contacts\n"
                 "6             5     3.6816         37\n"
                 "6             2     0.4648         11\n")
    cfg = _cfg_min(tmp_path)
    c = _top_contacts(cfg, f)
    # Res1 comes from the ligand mask, Res2 from the surroundings: the residue
    # worth reporting is Res2
    assert c[0]["residue"] == "FAD5"
    assert c[0]["ligand_residue"] == "LIG6"
    assert c[0]["frac_total"] == pytest.approx(3.682, abs=0.001)


def test_contacts_are_sorted_by_time_fraction(tmp_path):
    """By TotalFrac (how much contact there is), not by the number of distinct
    pairs."""
    from molechestra.s12_analyze import _top_contacts
    f = tmp_path / "c.dat"
    f.write_text("#Res1       #Res2  TotalFrac   Contacts\n"
                 "6             2     0.4000        99\n"
                 "6             5     3.0000         2\n")
    c = _top_contacts(_cfg_min(tmp_path), f)
    assert c[0]["frac_total"] == 3.0        # the longest one wins, not the 99
    assert c[0]["pairs_in_contact"] == 2


def test_radius_of_gyration_distinguishes_rog_from_rog_max(tmp_path):
    """'radgyr out' writes TWO columns: rog and rog[Max] (maximum distance to
    the centre of mass). They are not two radii of gyration."""
    from molechestra.s12_analyze import _series
    f = tmp_path / "rg.dat"
    f.write_text("#Frame            rog     rog[Max]\n"
                 "       1      22.2458      43.9479\n"
                 "       2      22.2287      42.9481\n")
    s = _series(f)
    assert set(s) == {"rog", "rog[Max]"}
    assert s["rog"][0] == pytest.approx(22.2458)
    assert s["rog[Max]"][0] == pytest.approx(43.9479)


def test_pca_nmwiz_carries_nmwizmask(tmp_path, monkeypatch):
    """Without 'nmwizmask', cpptraj uses the whole topology and aborts with
    'nmwiz topology size N does not match eigenvector size M', because the PCA
    is over a subset of atoms. The mask has to be the SAME one the covariance
    was computed with."""
    from molechestra import s12_analyze

    saved = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda cfg, name, script, **kw: saved.update(
                            {name: script}))
    cfg = _cfg_min(tmp_path)
    s12_analyze._ana_pca(cfg)
    script = saved["04_pca"]
    assert "nmwiz" in script
    assert "nmwizmask" in script
    assert "pca_modes.nmd" in script
    assert "diagmatrix" in script and "projection" in script

    # the nmwiz mask is the same as the 'matrix covar' one
    import re
    covar = re.search(r"matrix covar name COVAR (\S+)", script).group(1)
    nm = re.search(r"nmwizmask (\S+)", script).group(1)
    assert nm == covar


def test_pca_script_does_not_use_the_hist_action(tmp_path, monkeypatch):
    """Without explicit min/max, 'hist' leaves the file empty ('Set contains no
    data'). The landscape is plotted from pca_projection.dat."""
    from molechestra import s12_analyze

    saved = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda cfg, name, script, **kw: saved.update(
                            {name: script}))
    cfg = _cfg_min(tmp_path)
    s12_analyze._ana_pca(cfg)
    assert "\nhist " not in saved["04_pca"]


def test_pca_script_requests_the_total_variance(tmp_path, monkeypatch):
    from molechestra import s12_analyze

    saved = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda cfg, name, script, **kw: saved.update(
                            {name: script}))
    s12_analyze._ana_pca(_cfg_min(tmp_path))
    assert "atomicfluct" in saved["04_pca"]
    assert "pca_variance.dat" in saved["04_pca"]


def test_warns_about_an_empty_output_file(tmp_path, caplog):
    """cpptraj warns 'contains no data' and carries on with exit 0: if nobody
    checks, the analysis produces an empty file without anyone noticing."""
    import logging

    from molechestra.s12_analyze import _check_cpptraj_log
    log = tmp_path / "x.log"
    log.write_text("Warning: Set 'Hist_00009' contains no data.\n"
                   "Warning: File 'pca_hist2d.dat' has no sets containing "
                   "data.\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "04_pca")
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "empty output" in msgs


def test_accumulated_contact_can_exceed_one(tmp_path):
    """TotalFrac is the SUM over atom pairs, not a time fraction: values > 1
    are normal and must not be treated as an error."""
    from molechestra.s12_analyze import _top_contacts
    f = tmp_path / "c.dat"
    f.write_text("#Res1       #Res2  TotalFrac   Contacts\n"
                 "6             5    19.4000         37\n")
    c = _top_contacts(_cfg_min(tmp_path), f)
    assert c[0]["frac_total"] == pytest.approx(19.4)


def test_nmd_promises_only_what_exists(tmp_path, monkeypatch):
    """The report mentions pca_modes.nmd: it has to be a file that the cpptraj
    script really requests. That was the bug (F33): promising an output that
    cpptraj aborted on."""
    from molechestra import s12_analyze

    saved = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda cfg, name, script, **kw: saved.update(
                            {name: script}))
    cfg = _cfg_min(tmp_path)
    s12_analyze._ana_pca(cfg)
    script = saved["04_pca"]

    res = {"system": "X", "prmtop": "x.prmtop", "n_replicas": 1,
           "trajectories": [], "stride": 1, "reference": "first frame",
           "analyses": ["pca"],
           "topology": {"protein_mask": ":1-4", "n_protein_res": 4,
                        "n_chains": 1, "ligand_mask": ":6",
                        "ligand_resname": "LIG", "cofactor_mask": ":5",
                        "cofactor_resname": "FAD"},
           "replicas": {},
           "pca": {"modes": [{"mode": 1, "eigenvalue": 1.0,
                              "pct_variance": 50.0, "pct_cumulative": 50.0}],
                   "total_variance": 2.0, "n_eigenvalues_computed": 20,
                   "pct_covered_by_computed": 100.0}}
    md = s12_analyze._markdown(cfg, res)
    for fname in ("pca_projection.dat", "pca_modes.nmd"):
        assert fname in md, fname
        assert fname in script, f"{fname} is promised but not generated"
    # and the histogram, which cpptraj does not produce properly, is NOT
    # promised
    assert "pca_hist2d" not in md


# --------------------------------------------------------------------------- #
# C/#14: NAC = distance AND angle; prochiral face                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec,expected", [
    ("150", (150.0, 180.0)),
    ("90:130", (90.0, 130.0)),
    ("0:180", (0.0, 180.0)),
    (None, None),
    ("", None),
])
def test_parse_angle_range(spec, expected):
    from molechestra.s12_analyze import parse_angle_range
    assert parse_angle_range(spec) == expected


@pytest.mark.parametrize("spec", ["hello", "150:90", "-10:50", "10:200", "1:1"])
def test_parse_angle_range_invalid(spec):
    from molechestra.errors import PreflightError
    from molechestra.s12_analyze import parse_angle_range
    with pytest.raises(PreflightError):
        parse_angle_range(spec)


def test_without_angle_the_criterion_is_the_historical_one():
    """Without --nac-angle, %NAC has to be exactly the % under the usual
    cutoff: it cannot change what was already measured."""
    from molechestra.s12_analyze import nac_fractions

    d = [3.0, 3.5, 4.5, 3.2, 5.0]
    r = nac_fractions(d, None, None, 4.0, None)
    assert r["criterion"] == "distance only"
    assert r["pct_nac"] == r["pct_dist_ok"] == 60.0
    assert "pct_angle_ok" not in r


def test_angle_discards_close_but_misoriented_frames():
    """The point of the criterion: a pair at 3.5 A with the hydride facing the
    wrong way is NOT a reactive conformation."""
    from molechestra.s12_analyze import nac_fractions

    d = [3.0, 3.5, 3.2, 3.8]           # all four under the cutoff
    a = [170.0, 100.0, 160.0, 95.0]    # two well oriented, two not
    r = nac_fractions(d, a, None, 4.0, (150.0, 180.0))
    assert r["pct_dist_ok"] == 100.0
    assert r["pct_angle_ok"] == 50.0
    assert r["pct_nac"] == 50.0
    assert r["distance_only_overestimate"] == 50.0


def test_face_is_counted_only_over_nac_frames():
    """Which face the ligand shows does not matter when it is not in a
    reactive geometry."""
    from molechestra.s12_analyze import nac_fractions

    d = [3.0, 3.0, 3.0, 3.0, 9.0]
    a = [170.0, 170.0, 170.0, 170.0, 170.0]
    f = [1.0, 1.0, 1.0, -1.0, -1.0]     # the last one is not NAC (distance)
    r = nac_fractions(d, a, f, 4.0, (150.0, 180.0))
    assert r["nac_positive_face"] == 3
    assert r["nac_negative_face"] == 1   # frame 5 does not count
    assert r["face_ratio"] == 3.0
    assert r["face_excess_pct"] == 50.0


def test_a_single_face_does_not_divide_by_zero():
    from molechestra.s12_analyze import nac_fractions

    r = nac_fractions([3.0, 3.0], [170.0, 170.0], [1.0, 1.0], 4.0,
                      (150.0, 180.0))
    assert r["nac_negative_face"] == 0
    assert r["face_ratio"] == ">2"
    assert r["face_excess_pct"] == 100.0


def test_series_of_different_length_do_not_break():
    """cpptraj can write a column with one frame fewer if something is cut
    short."""
    from molechestra.s12_analyze import nac_fractions

    r = nac_fractions([3.0] * 10, [170.0] * 8, None, 4.0, (150.0, 180.0))
    assert r["n_frames"] == 8


def test_no_frames_returns_empty():
    from molechestra.s12_analyze import nac_fractions
    assert nac_fractions([], None, None, 4.0, None) == {}


def test_cpptraj_script_requests_angle_and_dihedral(tmp_path, monkeypatch):
    """The angle and the dihedral have to come from the SAME script as the
    distance, or the frames do not match."""
    from molechestra import s12_analyze as A

    cfg = _cfg_min(tmp_path)
    cfg.trajs = [tmp_path / "rep1.nc"]
    cfg.explicit_pairs = [("d1", ":9@C4N", ":10@C1")]
    cfg.triplets = [("t1", ":9@C4N", ":9@H4N", ":10@C1")]
    cfg.faces = [("f1", ":9@C4N", ":10@C1", ":10@N1", ":10@C9")]

    written = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda c, n, s, tag=None: written.update({n: s}))
    A._ana_dist(cfg)

    script = "".join(written.values())
    assert "distance " in script
    assert "angle a_t1 :9@C4N :9@H4N :10@C1" in script
    assert "dihedral f_f1 :9@C4N :10@C1 :10@N1 :10@C9" in script


def test_nac_angle_without_triplet_is_parsed():
    from molechestra.cli import build_parser
    args = build_parser().parse_args(["analyze", "--nac-angle", "150"])
    assert args.nac_angle == "150" and args.nac_triplet is None


def test_nac_flags_are_in_the_cli():
    from molechestra.cli import build_parser
    args = build_parser().parse_args([
        "analyze", "--nac-angle", "90:130",
        "--nac-triplet", "NDP@C4N:NDP@H4N:LIG@C1",
        "--nac-face", "NDP@C4N:LIG@C1:LIG@N1:LIG@C9"])
    assert args.nac_angle == "90:130"
    assert args.nac_triplet == "NDP@C4N:NDP@H4N:LIG@C1"
    assert args.nac_face == "NDP@C4N:LIG@C1:LIG@N1:LIG@C9"


# --------------------------------------------------------------------------- #
# C#16: the binding site and the local ligand RMSD                             #
# --------------------------------------------------------------------------- #
def _cfg_site(tmp_path, **kw):
    """Config with an 8-residue protein, a cofactor and a ligand."""
    from molechestra.s12_analyze import AnaCfg, TopoMap
    topo = TopoMap(resnames=["ALA"] * 8 + ["FAD", "LIG"],
                   protein=list(range(1, 9)), ligand=[10], cofactor=[9],
                   lig_resname="LIG", cof_resname="FAD",
                   chains=[(1, 8)])
    (tmp_path / "data").mkdir(exist_ok=True)
    base = {"work": tmp_path, "outdir": tmp_path, "prmtop": tmp_path / "p.prmtop",
                "trajs": [tmp_path / "r1.nc"], "ref": None, "analyses": ["rmsd"],
                "stride": 1, "start": 1, "stop": "last", "topo": topo, "cof_reactive": None,
                "lig_reactive": None, "nac_cutoff": 4.0, "clusters": 5, "pca_modes": 3,
                "cluster_bb": False, "sieve": 10, "cpptraj": "cpptraj", "force": False}
    base.update(kw)
    return AnaCfg(**base)


def test_residue_list_accepts_ranges_and_singles():
    from molechestra.s12_analyze import parse_residue_list
    assert parse_residue_list("12-15,45, 60") == [12, 13, 14, 15, 45, 60]
    assert parse_residue_list("7") == [7]
    # sorts and deduplicates: the mask has to be canonical
    assert parse_residue_list("9,3,9,3-4") == [3, 4, 9]


def test_a_malformed_residue_list_is_rejected():
    from molechestra.s12_analyze import parse_residue_list
    with pytest.raises(PreflightError):
        parse_residue_list("A:94")
    with pytest.raises(PreflightError) as e:
        parse_residue_list("20-10")
    assert "wrong way round" in str(e.value)


def test_maskout_is_read_by_column_NAME(tmp_path):
    """Blindly reading position 3 would return ATOM numbers as if they were
    residues if cpptraj changed the column order."""
    from molechestra.s12_analyze import parse_mask_residues
    f = tmp_path / "m.dat"
    f.write_text(
        "#Frame  AtomNum  Atom  ResNum  Res  MolNum\n"
        "     1      101    CA       7  ALA       1\n"
        "     1      102     C       7  ALA       1\n"
        "     1      210    CB      13  LEU       1\n")
    assert parse_mask_residues(f) == [7, 13]


def test_maskout_with_moved_columns_is_read_the_same(tmp_path):
    from molechestra.s12_analyze import parse_mask_residues
    f = tmp_path / "m.dat"
    f.write_text(
        "#Frame  AtomNum  Atom  Charge  ResNum  Res\n"
        "     1      101    CA   -0.03       7  ALA\n"
        "     1      210    CB    0.11      13  LEU\n")
    assert parse_mask_residues(f) == [7, 13]


def test_a_maskout_without_a_known_header_warns(tmp_path, caplog):
    from molechestra.s12_analyze import parse_mask_residues
    f = tmp_path / "m.dat"
    f.write_text("#a b c d e\n1 101 CA 7 ALA\n")
    with caplog.at_level("WARNING"):
        assert parse_mask_residues(f) == [7]
    assert any("ResNum" in r.getMessage() for r in caplog.records)


def test_site_is_detected_once_and_cached(tmp_path, monkeypatch):
    from molechestra import s12_analyze

    calls = []

    def fake(cfg, name, script, **kw):
        calls.append(script)
        (cfg.data / "site_mask.dat").write_text(
            "#Frame  AtomNum  Atom  ResNum  Res  MolNum\n"
            "     1       10    CA       2  ALA       1\n"
            "     1       20    CA       3  ALA       1\n"
            "     1       30    CA       5  ALA       1\n"
            "     1       40    CA       6  ALA       1\n"
            # the cofactor is close too, but it is NOT a protein site
            "     1       99    N5       9  FAD       2\n")

    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj", fake)
    cfg = _cfg_site(tmp_path)
    s12_analyze._resolve_site(cfg)
    assert cfg.site_residues == [2, 3, 5, 6]
    # the distance mask is evaluated on ONE frame, not per frame
    assert "trajin" in calls[0] and " 1 1 1" in calls[0]
    assert "(:10<:5)&!(:10)" in calls[0]
    assert (tmp_path / "site.dat").exists()

    # second run: the cache is reused, cpptraj is not called again
    cfg2 = _cfg_site(tmp_path)
    s12_analyze._resolve_site(cfg2)
    assert cfg2.site_residues == [2, 3, 5, 6]
    assert len(calls) == 1


def test_a_too_small_site_is_skipped_with_a_warning(tmp_path,
                                                        monkeypatch, caplog):
    """With 2 residues the fit is degenerate: better to report nothing than to
    report noise."""
    from molechestra import s12_analyze

    monkeypatch.setattr(
        "molechestra.analysis.cpptraj._cpptraj",
        lambda cfg, name, script, **kw: (cfg.data / "site_mask.dat").write_text(
            "#Frame  AtomNum  Atom  ResNum  Res  MolNum\n"
            "     1       10    CA       2  ALA       1\n"
            "     1       20    CA       3  ALA       1\n"))
    cfg = _cfg_site(tmp_path)
    with caplog.at_level("WARNING"):
        s12_analyze._resolve_site(cfg)
    assert cfg.site_residues == []
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "--site-radius" in msg and "--site-residues" in msg


def test_manual_site_residues_do_not_call_cpptraj(tmp_path,
                                                           monkeypatch):
    from molechestra import s12_analyze

    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj", lambda *a, **k: pytest.fail(
        "cpptraj should not run if the site came from --site-residues"))
    cfg = _cfg_site(tmp_path, site_residues=[2, 3, 4, 5])
    s12_analyze._resolve_site(cfg)
    assert cfg.site_residues == [2, 3, 4, 5]


def test_without_ligand_there_is_no_site(tmp_path, monkeypatch):
    from molechestra import s12_analyze
    from molechestra.s12_analyze import TopoMap

    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj", lambda *a, **k: pytest.fail(
        "without a ligand there is no site to detect"))
    cfg = _cfg_site(tmp_path)
    cfg.topo = TopoMap(resnames=["ALA"] * 8, protein=list(range(1, 9)))
    s12_analyze._resolve_site(cfg)
    assert cfg.site_residues == []


def test_fit_on_the_site_comes_AFTER_the_nofit_ones(tmp_path,
                                                          monkeypatch):
    """'rms' with fitting reorients the frame. If the local fit came first, the
    'nofit' RMSDs above would be measured in the wrong frame of reference."""
    from molechestra import s12_analyze

    saved = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda cfg, name, script, **kw: saved.update(
                            {name: script}))
    cfg = _cfg_site(tmp_path, site_residues=[2, 3, 5, 6])
    s12_analyze._ana_rmsd(cfg)
    s = saved["02_rmsd_rep1"]

    assert "rms sitio first :2-3,5-6@CA,C,N mass" in s
    assert "rms ligando_sitio first :10&!@H= nofit" in s
    assert "rep1_rmsd_site.dat" in s
    # order: the global fit, then the nofit ones, and only at the end the local
    # one
    assert s.index("rms bb ") < s.index("rms ligando ") < s.index("rms sitio ")
    assert s.index("rms sitio ") < s.index("rms ligando_sitio ")


def test_without_site_the_rmsd_script_is_unchanged(tmp_path, monkeypatch):
    from molechestra import s12_analyze

    saved = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda cfg, name, script, **kw: saved.update(
                            {name: script}))
    s12_analyze._ana_rmsd(_cfg_site(tmp_path))
    s = saved["02_rmsd_rep1"]
    assert "rms sitio" not in s and "rmsd_site.dat" not in s


def test_warns_when_the_global_ligand_rmsd_is_inflated(tmp_path,
                                                                 caplog):
    """The case behind C#16: the ligand seems to move 3.2 A but relative to
    the site it moved 0.8; the other 2.4 come from a distant loop."""
    from molechestra.s12_analyze import _log_summary

    cfg = _cfg_site(tmp_path, site_residues=[2, 3, 5, 6])
    res = {"replicas": {"rep1": {
        "rmsd_lig": {"ligando": {"mean": 3.2, "sd": 0.4, "min": 1.0,
                                 "max": 4.0, "final": 3.0, "n": 10}},
        "rmsd_site": {"ligando_sitio": {"mean": 0.8, "sd": 0.1, "min": 0.3,
                                         "max": 1.2, "final": 0.9, "n": 10}},
    }}}
    with caplog.at_level("WARNING"):
        _log_summary(cfg, res)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "referred to the site" in msg and "REST of the protein" in msg


def test_report_shows_the_site_with_residue_names(tmp_path):
    from molechestra.s12_analyze import _site_table

    res = {"topology": {"site_radius": 5.0, "site_residues": [2, 3, 5, 6],
                        "site_residue_names": ["ALA2", "ALA3", "ALA5",
                                               "ALA6"]},
           "replicas": {"rep1": {"rmsd_site": {
               "sitio": {"mean": 0.9, "sd": 0.1, "min": 0.2, "max": 1.4,
                         "final": 1.0},
               "ligando_sitio": {"mean": 0.8, "sd": 0.1, "min": 0.3,
                                 "max": 1.2, "final": 0.9}}}}}
    md = "\n".join(_site_table(res))
    assert "4 protein residues" in md and "`ALA2`" in md
    assert "ligando_sitio" in md and "5.0 A" in md
    # without a site, the block does not exist
    assert _site_table({"topology": {}, "replicas": {}}) == []


# --------------------------------------------------------------------------- #
# C#17: mmgbsa stays out of 'all' and is requested by name                     #
# --------------------------------------------------------------------------- #
def _work_min(tmp_path, monkeypatch, resnames=("ALA",) * 4 + ("FAD", "LIG",
                                               "WAT")):
    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames), name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    return work


def test_all_does_not_pull_in_mmgbsa(tmp_path, monkeypatch):
    """It is expensive (runs sander per frame) and it is the easiest method to
    cite wrongly: it has to be requested deliberately."""
    from molechestra.s12_analyze import ANALYSES, _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="all"))
    assert cfg.analyses == list(ANALYSES)
    assert "mmgbsa" not in cfg.analyses


def test_mmgbsa_is_requested_alone_or_with_all(tmp_path, monkeypatch):
    from molechestra.s12_analyze import ANALYSES, _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    assert _build_cfg(_ctx_analyze(work, analyses="mmgbsa")).analyses == \
        ["mmgbsa"]
    assert _build_cfg(_ctx_analyze(work, analyses="all,mmgbsa")).analyses == \
        list(ANALYSES) + ["mmgbsa"]
    # and the canonical order is respected: mmgbsa goes last
    cfg = _build_cfg(_ctx_analyze(work, analyses="mmgbsa,rmsd"))
    assert cfg.analyses == ["rmsd", "mmgbsa"]


def test_a_nonexistent_analysis_names_those_outside_all(tmp_path,
                                                             monkeypatch):
    from molechestra.s12_analyze import _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    with pytest.raises(PreflightError) as e:
        _build_cfg(_ctx_analyze(work, analyses="mmgsba"))   # deliberate typo
    assert "mmgbsa" in str(e.value) and "by name" in str(e.value)


def test_an_invalid_igb_aborts_listing_the_options(tmp_path, monkeypatch):
    """Radii and GB model have to be consistent; an igb that is not in the
    table has no radii to assign."""
    from molechestra.s12_analyze import _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    with pytest.raises(PreflightError) as e:
        _build_cfg(_ctx_analyze(work, analyses="mmgbsa", igb=3))
    assert "--igb 3" in str(e.value) and "OBC I" in str(e.value)


def test_mmgbsa_defaults_are_the_literature_ones(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="mmgbsa"))
    assert (cfg.igb, cfg.saltcon, cfg.mmgbsa_interval) == (2, 0.150, 1)
    assert cfg.mmgbsa_decomp is False


def test_without_ligand_there_is_no_binding_to_compute(tmp_path, caplog):
    """It cannot be reached through the CLI (map_topology already aborts if
    there is no ligand), but the guard is there so that MM/GBSA never runs on
    a system without an analyte."""
    from molechestra.s12_analyze import TopoMap, _ana_mmgbsa

    cfg = _cfg_site(tmp_path, analyses=["mmgbsa"])
    cfg.topo = TopoMap(resnames=["ALA"] * 8, protein=list(range(1, 9)))
    with caplog.at_level("WARNING"):
        _ana_mmgbsa(cfg)
    assert any("has no ligand" in r.getMessage() for r in caplog.records)


def test_missing_MMPBSA_is_reported_clearly(tmp_path, monkeypatch):
    from molechestra import s12_analyze
    from molechestra.s12_analyze import _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="mmgbsa"))
    monkeypatch.setattr("molechestra.analysis.energy.which", lambda b: None)
    with pytest.raises(PreflightError) as e:
        s12_analyze._ana_mmgbsa(cfg)
    assert "MMPBSA.py" in str(e.value) and "AmberTools" in str(e.value)


def test_receptor_includes_the_cofactor(tmp_path, monkeypatch):
    """The cofactor is part of the SITE, not of the analyte: the mask passed
    to ante-MMPBSA.py is only the ligand's, and the receptor is the rest."""
    from molechestra import s12_analyze
    from molechestra.s12_analyze import _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="mmgbsa", cof_resname="FAD"))
    saved = []
    monkeypatch.setattr("molechestra.analysis.energy.which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr("molechestra.analysis.energy.run_script",
                        lambda sh, **kw: saved.append(sh))
    with pytest.raises(StageError):        # there is no real ante-MMPBSA
        s12_analyze._ana_mmgbsa(cfg)

    sh = saved[0]
    assert "ante-MMPBSA.py" in sh
    # ligand :6, cofactor :5 -> the mask is only the ligand
    assert "-n ':6'" in sh
    assert ":5" not in sh.split("-n ")[1].split()[0]
    # and the radii go with igb=2
    assert "--radii=mbondi2" in sh


def test_radii_follow_the_requested_igb(tmp_path, monkeypatch):
    from molechestra import s12_analyze
    from molechestra.s12_analyze import _build_cfg

    work = _work_min(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="mmgbsa", igb=8))
    saved = []
    monkeypatch.setattr("molechestra.analysis.energy.which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr("molechestra.analysis.energy.run_script",
                        lambda sh, **kw: saved.append(sh))
    with pytest.raises(StageError):
        s12_analyze._ana_mmgbsa(cfg)
    assert "--radii=mbondi3" in saved[0]


# --------------------------------------------------------------------------- #
# F120: analyze's stripping and the ntwprt cut have to match                   #
# --------------------------------------------------------------------------- #
def _prmtop_with_atoms(tmp_path, residues, name="sys.prmtop"):
    """Fake prmtop with POINTERS, RESIDUE_LABEL and RESIDUE_POINTER: just
    enough to count atoms per residue. `residues` = [(resname, n_atoms)]."""
    natom = sum(n for _, n in residues)
    pointers, k = [], 1
    for _, n in residues:
        pointers.append(k)
        k += n
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
              "%FLAG POINTERS", "%FORMAT(10I8)",
              f"{natom:8d}" + "       0" * 10 + f"{len(residues):8d}",
              "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    names = [r for r, _ in residues]
    for i in range(0, len(names), 20):
        lines.append("".join(f"{r:<4}" for r in names[i:i + 20]))
    lines += ["%FLAG RESIDUE_POINTER", "%FORMAT(10I8)"]
    for i in range(0, len(pointers), 10):
        lines.append("".join(f"{x:8d}" for x in pointers[i:i + 10]))
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return p


@pytest.mark.parametrize("residues", [
    # 1CA2: the Zn after the ligand and before the addions counterions
    [("ALA", 10), ("LIG", 9), ("ZN", 1), ("Na+", 1), ("Cl-", 1), ("WAT", 3),
     ("WAT", 3)],
    # 1CLL: several consecutive Ca
    [("ALA", 10), ("CA", 1), ("CA", 1), ("LIG", 9), ("WAT", 3), ("Na+", 1)],
    # metal AFTER a water: both leave it out
    [("ALA", 10), ("LIG", 9), ("WAT", 3), ("ZN", 1), ("WAT", 3)],
    # crystal waters (--keep-waters) after the crystal ions
    [("ALA", 10), ("LIG", 9), ("MG", 1), ("WAT", 3), ("Cl-", 1), ("WAT", 3)],
    # the same resname on both sides of the cut (crystal MG and
    # --salt-cation MG): stripping by name would take the crystal one too
    [("ALA", 10), ("LIG", 9), ("MG", 1), ("WAT", 3), ("MG", 1), ("Cl-", 1),
     ("WAT", 3)],
])
def test_analyze_strips_exactly_what_ntwprt_leaves_out(tmp_path,
                                                                residues):
    from molechestra.s11_mdinputs import solute_atoms
    p = _prmtop_with_atoms(tmp_path, residues)
    tm = map_topology(p, lig_resname="LIG", cof_resname=None)
    # what the parmstrip mask REALLY removes (by name or number)
    spec = tm.mask_strip.lstrip(":").split(",")
    numbers = set()
    for x in spec:
        if x[:1].isdigit():
            a, _, b = x.partition("-")
            numbers.update(range(int(a), int(b or a) + 1))
    remaining = sum(n for i, (r, n) in enumerate(residues, 1)
                 if r not in spec and i not in numbers)
    assert remaining == solute_atoms(p)


def test_a_metal_after_the_water_goes_to_the_solvent(tmp_path):
    resn = ["ALA"] * 4 + ["LIG", "WAT", "ZN", "WAT"]
    tm = map_topology(_prmtop(tmp_path, resn), lig_resname="LIG",
                      cof_resname=None)
    assert 7 in tm.solvent and tm.others == {}


def test_a_strip_prmtop_from_another_mask_is_redone(tmp_path, monkeypatch,
                                                   caplog):
    """F120: the failed attempt left a strip.prmtop WITHOUT the Zn; reusing it
    repeated the error (and, in an old analysis, silently left out the
    metal)."""
    from molechestra.analysis import cpptraj as cp
    from molechestra.s12_analyze import AnaCfg
    residues = [("ALA", 10), ("LIG", 9), ("ZN", 1), ("Na+", 1), ("WAT", 3)]
    p = _prmtop_with_atoms(tmp_path, residues)
    out = tmp_path / "analysis"
    (out / "data").mkdir(parents=True)
    cfg = AnaCfg(
        work=tmp_path, outdir=out, prmtop=p, trajs=[], ref=None,
        analyses=["rmsd"], stride=1, start=1, stop="last",
        topo=map_topology(p, lig_resname="LIG", cof_resname=None),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=3, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False)
    # the old one: 19 atoms (without the Zn); the correct count is 20
    _prmtop_with_atoms(out, residues[:2], name=cfg.strip_prmtop.name)
    assert cfg.strip_prmtop.exists()
    runs = []
    monkeypatch.setattr(cp, "_cpptraj",
                        lambda c, name, script, **kw: runs.append(name))
    with caplog.at_level("WARNING"):
        cp._prep_stripped(cfg)
    assert runs == ["00_topology"]
    assert cfg.redo_stripped
    assert "19" in caplog.text and "20" in caplog.text


def test_with_the_strip_redone_the_cached_site_is_not_reused(tmp_path,
                                                                monkeypatch):
    """F120: site.dat was computed on the old solute (without the metal); if
    the stripping is redone, the site is recomputed."""
    from molechestra.analysis import cpptraj as cp
    from molechestra.s12_analyze import AnaCfg
    resn = ["ALA"] * 4 + ["LIG", "ZN", "WAT"]
    p = _prmtop(tmp_path, resn)
    out = tmp_path / "analysis"
    (out / "data").mkdir(parents=True)
    cfg = AnaCfg(
        work=tmp_path, outdir=out, prmtop=p, trajs=[], ref=None,
        analyses=["rmsd"], stride=1, start=1, stop="last",
        topo=map_topology(p, lig_resname="LIG", cof_resname=None),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=3, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False)
    (out / "site.dat").write_text("1,2\n", encoding="utf-8")
    runs = []
    monkeypatch.setattr(cp, "_cpptraj",
                        lambda c, name, script, **kw: runs.append(name))
    cfg.redo_stripped = True
    try:
        cp._resolve_site(cfg)
    except StageError:
        pass                      # without real cpptraj there is no site_mask.dat
    assert runs, "it reused the site.dat of the old solute"
