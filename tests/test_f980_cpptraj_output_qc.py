"""The log check of cpptraj misses the failures that write wrong numbers (F980).

Two failures measured with cpptraj V7.6.2 (AmberTools 26) on `tz2.ortho`,
both with return code 0 and both passing the check that was there:

  * `secstruct` (DSSP) on a trajectory WITHOUT amide hydrogens returns the
    H-bond-based assignments as zeros (Extended 1.0000 -> 0.0000 for residues
    2-4) and warns only `Warning: Res SER:1 is missing atoms H`.
  * `molsurf` writes `-1.0000` in one frame; the log carries no `Error:` and no
    `Warning:`, only the bare line `reroute(): cusp edge mismatch` printed in
    the middle of the progress bar.

Pure Python: no AmberTools needed, the logs and the .dat files are the ones
cpptraj wrote (copied literally).
"""

from __future__ import annotations

import logging

import pytest

from molechestra.analysis.cpptraj import _check_cpptraj_log
from molechestra.errors import StageError


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _in(tmp_path, script: str):
    """The .in of the step, which sits next to its log and with the same name.

    It is what says WHICH ACTION wrote each file, and that is what decides
    whether a negative value is impossible."""
    p = tmp_path / "step.in"
    p.write_text(script, encoding="utf-8")
    return p


def _log(tmp_path, body: str, datafiles: str = ""):
    """A cpptraj log: its body plus, if asked for, its DATAFILES section.

    The section is cpptraj's own report of WHICH files it wrote and of what
    kind, and it is what says which output can be checked.
    """
    p = tmp_path / "step.log"
    txt = ("\nCPPTRAJ: Trajectory Analysis. V7.6.2 (AmberTools)\n" + body)
    if datafiles:
        txt += datafiles
    txt += "\nTIME: Total execution time: 2.6923 seconds.\n"
    p.write_text(txt, encoding="utf-8")
    return p


def _dat(tmp_path, name: str, text: str):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# The warning of DSSP without hydrogens                                        #
# --------------------------------------------------------------------------- #
def test_f980_the_missing_atoms_warning_is_reported(tmp_path, caplog):
    """Measured: `secstruct` on tz2.ortho stripped of hydrogens returns the
    whole H-bond part of the table as zeros and says only this."""
    log = _log(tmp_path, "Warning: Res SER:1 is missing atoms H\n"
                         "Warning: Res TRP:2 is missing atoms H\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "secstruct", tmp_path)
    assert any("is missing atoms" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# The failure of molsurf, which does not go through 'Warning:'                 #
# --------------------------------------------------------------------------- #
MOLSURF_LOG = (
    "----- tz2.ortho.nc (1-10, 1) -----\n"
    " 0% 11% reroute(): cusp edge mismatch\n"
    "22% 33% 44% 56% 67% 78% 89% 100% Complete.\n"
    "\nRead 10 frames and processed 10 frames.\n")

MOLSURF_DATAFILES = "\nDATAFILES (1 total):\n  area.dat (Standard Data File):  ms_all\n"

# the file cpptraj wrote, frame by frame (the real values of the measurement)
MOLSURF_DAT = ("#Frame         ms_all\n"
               "       1   14487.1344\n"
               "       2   14468.0409\n"
               "       3      -1.0000\n"
               "       4   14490.2211\n")


def test_f980_a_failure_printed_without_a_prefix_is_reported(tmp_path, caplog):
    """`reroute(): cusp edge mismatch` carries no Error:/Warning: prefix, so
    the check that was there read it as a healthy log."""
    log = _log(tmp_path, MOLSURF_LOG)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "molsurf", tmp_path)
    assert any("cusp edge mismatch" in r.getMessage() for r in caplog.records)


def test_f980_a_negative_area_aborts(tmp_path):
    """-1.0000 in a column of areas: a number that cannot be published, and
    that would go into the mean without a word."""
    _dat(tmp_path, "area.dat", MOLSURF_DAT)
    _in(tmp_path, "parm x.parm7\nmolsurf ms_all out area.dat\nrun\nquit\n")
    log = _log(tmp_path, MOLSURF_LOG, MOLSURF_DATAFILES)
    with pytest.raises(StageError) as e:
        _check_cpptraj_log(log, "molsurf", tmp_path)
    msg = str(e.value)
    assert "area.dat" in msg and "ms_all" in msg
    assert "-1.0" in msg and "3" in msg          # the value and its frame


def test_f980_nan_in_the_data_aborts(tmp_path):
    _dat(tmp_path, "d.dat", "#Frame      d_C4N_C1\n"
                            "       1       3.4210\n"
                            "       2          nan\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  d.dat (Standard Data File):  d_C4N_C1\n")
    with pytest.raises(StageError, match="nan"):
        _check_cpptraj_log(log, "dist", tmp_path)


# --------------------------------------------------------------------------- #
# What must NOT fire                                                           #
# --------------------------------------------------------------------------- #
def test_f980_a_dihedral_does_not_fire(tmp_path):
    """The dihedral of the prochiral face is signed BY DEFINITION: its sign is
    the answer. A -1.0 there is a measurement, not a sentinel, and `dihedral`
    is not an action of non-negative value."""
    _dat(tmp_path, "rep1_face.dat", "#Frame       f_cara\n"
                                    "       1      -1.0000\n"
                                    "       2      23.4000\n"
                                    "       3      -1.0000\n")
    _in(tmp_path, "dihedral f_cara :1@C :1@CA :2@N :2@C out rep1_face.dat\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  rep1_face.dat (Standard Data File):  f_cara\n")
    _check_cpptraj_log(log, "dist", tmp_path)          # must not raise


# the 10 frames of `multidihedral chip resrange 2-12` over tz2.ortho: the
# dihedral of TRP 11 lives at 180 degrees and crosses to the other side in 3 of
# the 10 frames. A rule of "negative in a minority of the column" aborts here.
CHIP11 = ["169.1982", "167.7252", "168.1521", "173.0577", "176.1354",
          "-176.3555", "-178.5304", "175.3560", "-176.7515", "179.6152"]


def test_f980_a_dihedral_that_crosses_180_does_not_abort(tmp_path):
    """Measured with cpptraj V7.6.2 on tz2.ortho: an ordinary analysis of
    dihedrals has columns with a MINORITY of negative values and nothing is
    wrong with them. What decides is the action, not the shape of the data."""
    rows = "".join(f"{i:8d}    {v:>12s}\n" for i, v in enumerate(CHIP11, 1))
    _dat(tmp_path, "ang.dat", "#Frame       chip:11\n" + rows)
    _in(tmp_path, "multidihedral chip resrange 2-12 out ang.dat\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  ang.dat (Standard Data File):  chip:11\n")
    _check_cpptraj_log(log, "dihedrals", tmp_path)     # must not raise


def test_f980_a_column_that_already_goes_negative_does_not_fire(tmp_path):
    """A PCA projection goes to both sides of the mean: there is no sentinel
    to look for, and the check has to keep quiet."""
    _dat(tmp_path, "pca_projection.dat", "#Frame      Mode1      Mode2\n"
                                         "       1    -1.0000    12.5000\n"
                                         "       2    -8.3000    -4.1000\n"
                                         "       3     9.1000     2.2000\n")
    _in(tmp_path, "crdaction CRD projection PROY modes MODOS :1-13@CA "
                  "beg 1 end 2 out pca_projection.dat\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  pca_projection.dat (Standard Data File):  "
                             "Mode1 Mode2\n")
    _check_cpptraj_log(log, "pca", tmp_path)           # must not raise


def test_f980_a_table_of_cluster_numbers_is_not_a_magnitude(tmp_path, caplog):
    """`cluster` writes the cluster number of each frame: it starts at 0, and
    a frame that belongs to no cluster comes out negative. A run with a single
    cluster is a file full of zeros and nothing is wrong with it (measured on
    tz2.ortho with `cluster dbscan minpoints 4 epsilon 0.4`)."""
    _dat(tmp_path, "clust_lig.dat", "#Frame            CLIG\n"
                                    "       1            0\n"
                                    "       2            0\n"
                                    "       3           -1\n")
    _in(tmp_path, "cluster CLIG crdset CRD :6&!@H= rms nofit dbscan "
                  "minpoints 5 epsilon 0.3 out clust_lig.dat\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  clust_lig.dat (Standard Data File):  CLIG\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "cluster", tmp_path)   # must not raise
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_f980_a_healthy_table_passes(tmp_path, caplog):
    _dat(tmp_path, "rmsd.dat", "#Frame          bb     ligando\n"
                               "       1      0.0000      1.2500\n"
                               "       2      0.7500      1.7500\n")
    _in(tmp_path, "rms bb first :1-13@CA,C,N mass out rmsd.dat\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  rmsd.dat (Standard Data File):  bb ligando\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "rmsd", tmp_path)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --------------------------------------------------------------------------- #
# A table that is all zeros                                                    #
# --------------------------------------------------------------------------- #
def test_f980_a_table_of_zeros_warns(tmp_path, caplog):
    """A mask that selects the WRONG atoms -not none of them- gives a table of
    zeros and cpptraj says nothing (measured with the hydrogen bonds of a
    ligand whose atoms are not named N*/O*, F981). The warning has to name the
    other reading too: a ligand that left the pocket gives exactly this."""
    _dat(tmp_path, "rep1_contacts.dat", "#Frame       Contacts\n"
                                        "       1         0.0000\n"
                                        "       2         0.0000\n"
                                        "       3         0.0000\n")
    _in(tmp_path, "nativecontacts :6&!@H= :1-4&!@H= byresidue distance 4.5 "
                  "out rep1_contacts.dat\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  rep1_contacts.dat (Standard Data File):  "
                             "Contacts\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "contacts", tmp_path)
    said = [r.getMessage() for r in caplog.records]
    assert any("rep1_contacts.dat" in m and "zero" in m.lower() for m in said)
    assert any("genuinely nothing there" in m for m in said), said


def test_f980_a_setup_that_did_not_complete_is_reported(tmp_path, caplog):
    """A mask that selects nothing says something DIFFERENT in each action
    (measured with cpptraj V7.6.2): `distance` says "One or both masks have no
    atoms", `nativecontacts` "Nothing selected for", `hbond` "DonorMask has no
    atoms". The only line they all share is this one, and without it the
    hydrogen bonds, the contacts and the site check let an empty mask through
    with rc=0 and no file."""
    log = _log(tmp_path, "Warning: DonorMask has no atoms.\n"
                         "Warning: Setup incomplete for [hbond]: Skipping\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "hbonds", tmp_path)
    assert any("Setup incomplete" in r.getMessage() for r in caplog.records)


def test_f980_only_the_files_cpptraj_says_it_wrote_are_read(tmp_path, caplog):
    """The list comes from the DATAFILES section of the log, and only the
    tables ('Standard Data File'): a .gnu matrix or a repout .pdb is not a
    column of numbers."""
    _dat(tmp_path, "ss.gnu", "set pm3d map corners2color c1\n")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  ss.gnu (Gnuplot File):  SER:1 TRP:2\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_cpptraj_log(log, "secstruct", tmp_path)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_f980_the_table_is_found_through_the_in_script(tmp_path):
    """cpptraj reports in DATAFILES the BASE NAME of the file, not the path it
    was given: the .in of a real run says `out analysis/data/rep1_rmsd_bb.dat`
    and its log says `rep1_rmsd_bb.dat`. Without resolving it through the .in
    the check reads nothing in a real run."""
    data = tmp_path / "analysis" / "data"
    data.mkdir(parents=True)
    (data / "rep1_rmsd_bb.dat").write_text(
        "#Frame            bb\n       1        0.3600\n"
        "       2       -1.0000\n", encoding="utf-8")
    (tmp_path / "step.in").write_text(
        "parm analysis/strip.prmtop\n"
        "rms bb first :1-13@CA,C,N mass out analysis/data/rep1_rmsd_bb.dat\n"
        "run\nquit\n", encoding="utf-8")
    log = _log(tmp_path, "", "\nDATAFILES (1 total):\n"
                             "  rep1_rmsd_bb.dat (Standard Data File):  bb\n")
    with pytest.raises(StageError, match="rep1_rmsd_bb.dat"):
        _check_cpptraj_log(log, "rmsd", tmp_path)


def test_f980_every_run_of_the_script_is_read(tmp_path):
    """The RMSF goes in two passes, so cpptraj prints one DATAFILES section
    per `run`: reading only the first one would leave the table that matters
    unchecked."""
    _dat(tmp_path, "first.dat", "#Frame      a\n       1      1.0\n")
    _dat(tmp_path, "area.dat", MOLSURF_DAT)
    _in(tmp_path, "rms a first :1@CA out first.dat\nrun\n"
                  "molsurf ms_all out area.dat\nrun\nquit\n")
    log = _log(tmp_path,
               "\nDATAFILES (1 total):\n"
               "  first.dat (Standard Data File):  a\n"
               "\nRUN TIMING:\n"
               "---------- RUN END ------------\n"
               + MOLSURF_DATAFILES)
    with pytest.raises(StageError, match="area.dat"):
        _check_cpptraj_log(log, "rmsf", tmp_path)


def test_f980_without_the_work_dir_nothing_is_read(tmp_path):
    """The paths of DATAFILES are relative to the directory cpptraj ran in.
    Without it the data check is skipped instead of guessing (the old callers
    keep working)."""
    _dat(tmp_path, "area.dat", MOLSURF_DAT)
    log = _log(tmp_path, "", MOLSURF_DATAFILES)
    _check_cpptraj_log(log, "molsurf")                 # must not raise
