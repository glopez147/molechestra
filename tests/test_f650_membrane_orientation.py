"""F650-F651: two report-only checks of the orientation of a protein in a bilayer.

F650  `--membrane` oriented with MEMEMBED (or took `--membrane-preoriented`)
      and never compared the result with OPM. On a real 1AFO run (the GPU station, RTX 5080,
      2026-12-06) MEMEMBED left the dimer's membrane normal ~50 deg away from
      OPM's (helix tilts 40-47 deg against OPM's 14-18 deg) and nothing said so.
F651  nothing warned when the oriented protein only occupies one leaflet (a
      transmembrane protein left under or over the membrane).

Both REPORT and never abort. No test touches the network: the download is
mocked.
"""

from __future__ import annotations

import io
import logging
import urllib.error
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from molechestra import membrane_orient as mo  # noqa: E402

LIPIDS = frozenset({"PC", "PA", "OL"})


# --------------------------------------------------------------------------- #
# synthetic structures                                                         #
# --------------------------------------------------------------------------- #
def _line(serial, name, resname, chain, resseq, xyz, element, record="ATOM"):
    x, y, z = xyz
    return (f"{record:<6}{serial:5d} {name:<4} {resname:<3} {chain:1}"
            f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            f"          {element:>2}\n")


def _helix(n=20):
    """Heavy atoms of a fake helix along z through the origin: N, CA, C per
    residue, irregular enough that the rigid fit is well defined."""
    atoms = []
    for i in range(n):
        for j, name in enumerate(("N", "CA", "C")):
            ang = np.radians(100 * i + 30 * j)
            atoms.append((i, name, np.array([2.3 * np.cos(ang),
                                             2.3 * np.sin(ang),
                                             1.5 * i + 0.5 * j - 15.0])))
    return atoms


def _rot_x(deg):
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)],
                     [0, np.sin(t), np.cos(t)]])


def _write(path: Path, rows, extra_head="", extra_tail=""):
    path.write_text(extra_head + "".join(rows) + extra_tail + "END\n",
                    encoding="utf-8")
    return path


def _system(tmp_path, *, placed_rot=np.eye(3), placed_shift=(0, 0, 0),
            opm_rot=np.eye(3), opm_shift=(0, 0, 0), deposited_shift=(7, -3, 4),
            p_bands=(-19.0, 19.0), header="HEADER    MEMBRANE PROTEIN"
            "                        01-JAN-00   1ABC              \n",
            n=20):
    """deposited (full.pdb, author numbering 101...) -> complex_tleap.pdb
    (renumbered from 1, same coordinates) -> bilayer.pdb (rotated/shifted
    solute first, then two bands of lipid P atoms) and an OPM file."""
    helix = _helix(n)
    dep = [(i, n, x + np.array(deposited_shift)) for i, n, x in helix]
    full, cplx, packed, opm = [], [], [], []
    s = 0
    for i, name, x in dep:
        s += 1
        full.append(_line(s, name, "ALA", "A", 101 + i, x, name[0]))
        cplx.append(_line(s, name, "ALA", "A", 1 + i, x, name[0]))
    for i, name, x in helix:
        pl = x @ placed_rot.T + np.array(placed_shift)
        op = x @ opm_rot.T + np.array(opm_shift)
        packed.append(_line(len(packed) + 1, name, "ALA", "A",
                            1 + i, pl, name[0]))
        opm.append(_line(len(opm) + 1, name, "ALA", "A", 101 + i, op,
                         name[0]))
    # lipid phosphorus atoms, 9 per leaflet
    r = 0
    for z in p_bands:
        for k in range(9):
            r += 1
            packed.append(_line(1000 + r, "P", "PC", " ", 200 + r,
                                (30 + 8 * (k % 3), 30 + 8 * (k // 3), z), "P"))
    d = tmp_path
    _write(d / "full.pdb", full, extra_head=header)
    _write(d / "complex_tleap.pdb", cplx)
    _write(d / "bilayer.pdb", packed)
    _write(d / "opm_1abc.pdb", opm,
           extra_head="REMARK      1/2 of bilayer thickness:   15.0\n",
           extra_tail=_line(9999, "N", "DUM", " ", 999, (0, 0, -15.0), "N",
                            record="HETATM"))
    return d


# --------------------------------------------------------------------------- #
# F650: the comparison with OPM                                                #
# --------------------------------------------------------------------------- #
def test_f650_tilt_and_depth_against_opm_are_measured(tmp_path):
    d = _system(tmp_path, placed_rot=_rot_x(30), placed_shift=(5, 5, 3.0),
                opm_shift=(-2, 1, -1.0))
    pairs = mo.solute_pairs(d / "complex_tleap.pdb", d / "bilayer.pdb")
    planes = mo.leaflet_planes(d / "bilayer.pdb", LIPIDS)
    res = mo.compare_with_opm(pairs, d / "full.pdb", d / "opm_1abc.pdb",
                              z_mid=sum(planes) / 2)
    assert res["paired_atoms"] == 60
    assert res["tilt_deg"] == pytest.approx(30.0, abs=0.05)
    assert res["flipped"] is False
    # the centre of the helix is at z = 0 of its own frame (+ the shifts)
    assert res["centre_z"] == pytest.approx(3.0 + mo_centre_z(30), abs=0.01)
    assert res["opm_centre_z"] == pytest.approx(-1.0 + mo_centre_z(0),
                                                abs=0.01)
    assert res["opm_half_thickness"] == pytest.approx(15.0)
    assert res["fit_rmsd"] == pytest.approx(0.0, abs=0.01)


def mo_centre_z(deg):
    pts = np.array([x for _, _, x in _helix()]) @ _rot_x(deg).T
    return float(pts[:, 2].mean())


def test_f650_upside_down_is_reported_as_flipped(tmp_path):
    d = _system(tmp_path, placed_rot=_rot_x(175))
    pairs = mo.solute_pairs(d / "complex_tleap.pdb", d / "bilayer.pdb")
    res = mo.compare_with_opm(pairs, d / "full.pdb", d / "opm_1abc.pdb",
                              z_mid=0.0)
    assert res["flipped"] is True
    assert res["tilt_deg"] == pytest.approx(5.0, abs=0.05)


def test_f650_moved_structure_is_not_comparable(tmp_path):
    """complex_tleap no longer shares coordinates with full.pdb (e.g. modelled
    loops): the comparison is skipped with a reason, never guessed."""
    d = _system(tmp_path)
    text = (d / "full.pdb").read_text()
    rows = []
    for ln in text.splitlines(keepends=True):
        if ln.startswith("ATOM"):
            ln = ln[:30] + f"{float(ln[30:38]) + 0.5:8.3f}" + ln[38:]
        rows.append(ln)
    (d / "full.pdb").write_text("".join(rows))
    pairs = mo.solute_pairs(d / "complex_tleap.pdb", d / "bilayer.pdb")
    with pytest.raises(mo.NotComparable, match="coordinates"):
        mo.compare_with_opm(pairs, d / "full.pdb", d / "opm_1abc.pdb",
                            z_mid=0.0)


def test_f650_pdb_id_is_read_from_header_or_mmcif(tmp_path):
    d = _system(tmp_path)
    assert mo.pdb_id_of(d / "full.pdb") == "1ABC"
    cif = tmp_path / "input.cif"
    cif.write_text("data_6R2Q\n_entry.id   6R2Q \n")
    assert mo.pdb_id_of(cif) == "6R2Q"
    (tmp_path / "x.pdb").write_text("ATOM      1  N   ALA A   1\n")
    assert mo.pdb_id_of(tmp_path / "x.pdb") is None


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_f650_opm_download_is_cached_and_404_means_not_in_opm(tmp_path):
    calls = []

    def fake(url, timeout):
        calls.append(url)
        if "9zzz" in url:
            raise urllib.error.HTTPError(url, 404, "nf", {}, None)
        return _Resp(b"REMARK x\nATOM      1  N   ALA A   1   0.0\n")

    got = mo.fetch_opm("1ABC", tmp_path, urlopen=fake)
    assert got == tmp_path / "opm_1abc.pdb" and got.is_file()
    assert calls == [mo.OPM_URL.format(pdb_id="1abc")]
    mo.fetch_opm("1ABC", tmp_path, urlopen=fake)          # cached
    assert len(calls) == 1
    assert mo.fetch_opm("9ZZZ", tmp_path, urlopen=fake) is None


def test_f650_no_network_is_one_warning_and_never_aborts(tmp_path, caplog):
    d = _system(tmp_path)
    (d / "opm_1abc.pdb").unlink()

    def offline(url, timeout):
        raise urllib.error.URLError("no route to host")

    caplog.set_level(logging.INFO, logger="molechestra")
    rep = mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=None, asymmetric=False, lipid_resnames=LIPIDS,
        urlopen=offline)
    assert rep["opm"]["status"] == "unavailable"
    assert "could not be reached" in caplog.text


def test_f650_report_with_local_opm_file_and_flip_warning(tmp_path, caplog):
    d = _system(tmp_path, placed_rot=_rot_x(170))
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=str(d / "opm_1abc.pdb"), asymmetric=True,
        lipid_resnames=LIPIDS, urlopen=None)
    assert rep["opm"]["status"] == "compared"
    assert rep["opm"]["flipped"] is True
    warn = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("OTHER WAY UP" in r.getMessage() for r in warn)
    # asymmetric: says which group of --membrane ended at -z (F526)
    assert any("LOWER" in r.getMessage() for r in warn)


def test_f650_off_skips_the_comparison(tmp_path):
    d = _system(tmp_path)

    def boom(url, timeout):
        raise AssertionError("must not download")

    rep = mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec="off", asymmetric=False,
        lipid_resnames=LIPIDS, urlopen=boom)
    assert rep["opm"]["status"] == "off"


def test_f650_a_broken_check_never_aborts_the_stage(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = mo.orientation_report(
        work=tmp_path, complex_pdb=tmp_path / "missing.pdb",
        packed_pdb=tmp_path / "missing2.pdb", deposited_pdb=None,
        input_copy=None, spec="off", asymmetric=False,
        lipid_resnames=LIPIDS, urlopen=None)
    assert rep["leaflets"]["status"] == "not checked"
    assert "could not be checked" in caplog.text


def test_f650_tleap_stage_runs_and_records_the_report(tmp_path, monkeypatch):
    """F925: by running the stage (faked), not by reading its source."""
    from tleap_stage_harness import called, run_membrane

    run = run_membrane(tmp_path, monkeypatch, membrane_orient="ppm3")
    (args, kw), = called(run, "orientation_report")
    assert kw["complex_pdb"] == run.complex_pdb
    assert kw["packed_pdb"].name == "bilayer.pdb"
    assert kw["method"] == "ppm3"
    # after packing: the report measures the bilayer that was built
    names = [n for n, _a, _k in run.calls]
    assert names.index("membrane.command") < names.index("orientation_report")
    assert run.extra["orientation_check"] == {"report": "stand-in"}


def test_f650_membrane_opm_is_an_orphan_flag_but_not_a_stage_arg():
    from molechestra import membrane
    from molechestra.state import STAGE_ARGS
    assert "membrane_opm" in membrane.SUBFLAGS
    assert all("membrane_opm" not in v for v in STAGE_ARGS.values())


# --------------------------------------------------------------------------- #
# F651: protein in one leaflet only                                            #
# --------------------------------------------------------------------------- #
def test_f651_transmembrane_protein_does_not_warn(tmp_path, caplog):
    d = _system(tmp_path)               # helix from z=-15 to +14.5
    pairs = mo.solute_pairs(d / "complex_tleap.pdb", d / "bilayer.pdb")
    occ = mo.leaflet_occupancy(pairs, mo.leaflet_planes(d / "bilayer.pdb",
                                                        LIPIDS))
    assert occ["upper"] > 0 and occ["lower"] > 0
    assert mo.one_leaflet_warning(occ) is None


def test_f651_protein_in_one_leaflet_warns(tmp_path):
    d = _system(tmp_path, placed_shift=(0, 0, 25.0))   # z from +10 to +39.5
    pairs = mo.solute_pairs(d / "complex_tleap.pdb", d / "bilayer.pdb")
    occ = mo.leaflet_occupancy(pairs, mo.leaflet_planes(d / "bilayer.pdb",
                                                        LIPIDS))
    assert occ["lower"] == 0 and occ["upper"] > 0
    msg = mo.one_leaflet_warning(occ)
    assert "upper leaflet only" in msg and "peripheral" in msg


def test_f651_protein_outside_the_bilayer_warns(tmp_path):
    d = _system(tmp_path, placed_shift=(0, 0, 60.0))
    pairs = mo.solute_pairs(d / "complex_tleap.pdb", d / "bilayer.pdb")
    occ = mo.leaflet_occupancy(pairs, mo.leaflet_planes(d / "bilayer.pdb",
                                                        LIPIDS))
    assert occ["upper"] == 0 and occ["lower"] == 0
    assert "neither leaflet" in mo.one_leaflet_warning(occ)


def test_f650_a_cut_download_never_aborts(tmp_path, caplog):
    """http.client.IncompleteRead is an HTTPException, not an OSError: it
    used to escape the report and stop the stage (review of F650)."""
    import http.client
    d = _system(tmp_path)
    (d / "opm_1abc.pdb").unlink()

    def cut(url, timeout):
        raise http.client.IncompleteRead(b"ATOM", 1000)

    caplog.set_level(logging.INFO, logger="molechestra")
    rep = mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=None, asymmetric=False, lipid_resnames=LIPIDS,
        urlopen=cut)
    assert rep["opm"]["status"] == "unavailable"


def test_f650_flip_is_info_in_a_symmetric_bilayer_and_provenance_kept(
        tmp_path, caplog):
    d = _system(tmp_path, placed_rot=_rot_x(170))
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=str(d / "opm_1abc.pdb"), asymmetric=False,
        lipid_resnames=LIPIDS, urlopen=None)
    assert rep["opm"]["flipped"] is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(rep["opm"]["opm_sha256"]) == 64
    assert rep["opm"]["normal_angle_deg"] == pytest.approx(170.0, abs=0.05)


# --------------------------------------------------------------------------- #
# F650 decision: the tilt alarm (Lomize et al., NAR 2012)                       #
# --------------------------------------------------------------------------- #
def _report(d, caplog):
    caplog.set_level(logging.INFO, logger="molechestra")
    return mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=str(d / "opm_1abc.pdb"), asymmetric=False,
        lipid_resnames=LIPIDS, urlopen=None)


def _tilt_warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING
            and "above the alarm" in r.getMessage()]


#: a helix that OPM places across its whole hydrophobic slab (+-15 A):
#: 26 residues from z = -19 to +19.5 once shifted
_TM = {"n": 26, "opm_shift": (0, 0, -4.0)}


def test_f650_tilt_threshold_is_registered_with_its_source():
    from molechestra.defaults import DEFAULTS
    d = DEFAULTS["opm_tilt_alarm_deg"]
    assert d.value == 5.0 and d.flag is False
    assert "10.1093/nar/gkr703" in d.source
    assert mo.OPM_TILT_ALARM_DEG == 5.0


def test_f650_tilt_beyond_opm_uncertainty_warns_for_a_tm_protein(
        tmp_path, caplog):
    d = _system(tmp_path, placed_rot=_rot_x(12), **_TM)
    rep = _report(d, caplog)
    assert rep["opm"]["paired_span_both_planes"] is True
    assert rep["opm"]["tilt_alarm"] is True
    assert rep["opm"]["tilt_alarm_deg"] == 5.0
    assert "gkr703" in rep["opm"]["tilt_alarm_source"]
    warn = _tilt_warnings(caplog)
    assert len(warn) == 1 and "12.0 deg" in warn[0]
    # says what the 5 deg is: a bound on the scalar tilt, applied to a
    # stricter metric (review of eb68fcd)
    assert "SCALAR tilt" in warn[0] and "never later" in warn[0]


def test_f650_tilt_within_opm_uncertainty_and_any_depth_do_not_warn(
        tmp_path, caplog):
    """3 deg is inside OPM's ~5 deg; the depth has no published bound for
    the centre of the protein, so even 6 A along z is only reported."""
    d = _system(tmp_path, placed_rot=_rot_x(3), placed_shift=(0, 0, 6.0),
                **_TM)
    rep = _report(d, caplog)
    assert rep["opm"]["tilt_alarm"] is False
    assert not _tilt_warnings(caplog)
    assert "no threshold on the depth" in caplog.text


def test_f650_flipped_tm_protein_is_judged_on_the_folded_tilt(
        tmp_path, caplog):
    d = _system(tmp_path, placed_rot=_rot_x(177), **_TM)
    rep = _report(d, caplog)
    assert rep["opm"]["flipped"] is True
    assert rep["opm"]["tilt_alarm"] is False


def test_f650_peripheral_protein_in_opm_gets_no_tilt_alarm(tmp_path, caplog):
    """OPM puts the short helix on one side of its slab only: for peripheral
    proteins the same paper gives an uncertainty of up to 50 deg, so no
    alarm, and the report says why."""
    d = _system(tmp_path, placed_rot=_rot_x(20), opm_shift=(0, 0, 25.0))
    rep = _report(d, caplog)
    assert rep["opm"]["paired_span_both_planes"] is False
    assert rep["opm"]["tilt_alarm"] is None
    assert not _tilt_warnings(caplog)
    assert "paired atoms do not reach both" in caplog.text
    assert "60 of 60 solute heavy atoms paired" in caplog.text
    assert rep["opm"]["paired_atoms"] == 60
    assert rep["opm"]["solute_heavy_atoms"] == 60


def test_f650_no_thickness_remark_gives_no_tilt_alarm(tmp_path, caplog):
    d = _system(tmp_path, placed_rot=_rot_x(12), **_TM)
    opm = d / "opm_1abc.pdb"
    opm.write_text("".join(ln for ln in opm.read_text().splitlines(True)
                           if "bilayer thickness" not in ln))
    rep = _report(d, caplog)
    assert rep["opm"]["opm_half_thickness"] is None
    assert rep["opm"]["paired_span_both_planes"] is None
    assert rep["opm"]["tilt_alarm"] is None
    assert not _tilt_warnings(caplog)
    assert "unknown" in caplog.text


@pytest.mark.parametrize("method, advises_ppm3",
                         [("ppm3", False), ("memembed", True),
                          ("preoriented", True), (None, True)])
def test_f790_tilt_alarm_does_not_advise_ppm3_after_ppm3(tmp_path, caplog,
                                                          method,
                                                          advises_ppm3):
    """e2e of 2026-12-17 (1AFO, 2KYH, PPM3 by default): the alarm told the
    user to "try --membrane-orient ppm3" on a protein PPM3 had just placed."""
    d = _system(tmp_path, placed_rot=_rot_x(12), **_TM)
    caplog.set_level(logging.INFO, logger="molechestra")
    mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=str(d / "opm_1abc.pdb"), asymmetric=False,
        lipid_resnames=LIPIDS, urlopen=None, method=method)
    warn = _tilt_warnings(caplog)
    assert len(warn) == 1
    assert ("try --membrane-orient ppm3" in warn[0]) is advises_ppm3
    if method == "ppm3":
        assert "already oriented with PPM3" in warn[0]


@pytest.mark.parametrize("deg, alarm", [(5.0, False), (5.2, True)])
def test_f650_tilt_alarm_edge_is_strictly_above_5_deg(tmp_path, caplog, deg,
                                                       alarm):
    d = _system(tmp_path, placed_rot=_rot_x(deg), **_TM)
    rep = _report(d, caplog)
    assert rep["opm"]["tilt_deg"] == pytest.approx(deg, abs=0.01)
    assert rep["opm"]["tilt_alarm"] is alarm
    assert bool(_tilt_warnings(caplog)) is alarm
