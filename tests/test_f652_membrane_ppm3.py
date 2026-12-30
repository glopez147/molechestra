"""F652: PPM3 as an orientation method of `--membrane` (`--membrane-orient ppm3`).

Until now the protein was oriented by MEMEMBED or taken as it came
(`--membrane-preoriented`). PPM3 (the method behind OPM, shipped with
AmberTools 26 as `immers`) is run by molechestra itself, as ProPrep v1.22+ does:
only the rigid move is taken from its output (which keeps only the residues of
its library) and applied to the WHOLE complex, which packmol-memgen then gets
as pre-oriented. MEMEMBED stays the default.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from molechestra import membrane_orient as mo  # noqa: E402
from molechestra.errors import PreflightError  # noqa: E402


def _line(serial, name, resname, chain, resseq, xyz, element, record="ATOM"):
    x, y, z = xyz
    return (f"{record:<6}{serial:5d} {name:<4} {resname:<3} {chain:1}"
            f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            f"          {element:>2}\n")


def _complex(path: Path):
    """Two short chains, with hydrogens and a ligand PPM3 would drop."""
    rows, xyz = [], []
    s = 0
    for ch, off in (("A", 0.0), ("B", 9.0)):
        for i in range(8):
            for j, name in enumerate(("N", "CA", "C", "H")):
                ang = np.radians(100 * i + 35 * j)
                p = np.array([2.3 * np.cos(ang) + off, 2.3 * np.sin(ang),
                              1.5 * i + 0.4 * j])
                s += 1
                rows.append(_line(s, name, "ALA", ch, i + 1, p, name[0]))
                xyz.append(p)
    s += 1
    rows.append(_line(s, "C1", "LIG", "A", 99, (1, 1, 1), "C",
                      record="HETATM"))
    xyz.append(np.array([1.0, 1.0, 1.0]))
    path.write_text("".join(rows) + "END\n", encoding="utf-8")
    return np.array(xyz)


def _rot(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0],
                     [-np.sin(t), 0, np.cos(t)]])


def _fake_ppm3(rot, shift, *, jitter=0.0):
    """A runner that writes what PPM3 would: the heavy ATOM records it knows,
    moved rigidly, plus its DUM membrane atoms."""
    def run(workdir: Path, inp: Path):
        rows = []
        for ln in inp.read_text().splitlines():
            if not ln.startswith("ATOM") or ln[12:16].strip().startswith("H"):
                continue
            p = np.array([float(ln[30:38]), float(ln[38:46]),
                          float(ln[46:54])]) @ rot.T + shift
            p = p + jitter * np.sin(np.arange(3) + len(rows))
            rows.append(ln[:30] + f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                        + ln[54:] + "\n")
        rows.append(_line(9000, "O", "DUM", " ", 900, (0, 0, 15.0), "O",
                          record="HETATM"))
        (workdir / "ppm3inout.pdb").write_text("".join(rows))
        (workdir / "ppm3.log").write_text(
            "ppm3in.pdb emin=   -36.0 thickn= 25.8+- 1.0 tilt=     8.+-    6.\n")
    return run


def test_f652_whole_complex_is_moved_by_ppm3s_rigid_transform(tmp_path):
    xyz = _complex(tmp_path / "complex_tleap.pdb")
    rot, shift = _rot(40), np.array([3.0, -2.0, 11.0])
    out, info = mo.orient_with_ppm3(
        tmp_path / "complex_tleap.pdb", tmp_path,
        runner=_fake_ppm3(rot, shift))
    assert out == tmp_path / "complex_tleap_ppm3.pdb"
    got = [ln for ln in out.read_text().splitlines()
           if ln.startswith(("ATOM", "HETATM"))]
    assert len(got) == len(xyz)                 # H and the ligand kept
    moved = np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
                      for ln in got])
    assert np.allclose(moved, xyz @ rot.T + shift, atol=2e-3)
    assert info["fit_rmsd"] < 0.01
    assert info["atoms_matched"] == 2 * 8 * 3
    assert "emin=" in info["ppm3_result"]


def test_f652_ppm3_deck_is_packmol_memgens_single_planar_bilayer(tmp_path):
    _complex(tmp_path / "c.pdb")
    deck = mo.ppm3_deck(tmp_path / "c.pdb", input_name="ppm3in.pdb")
    assert deck == "2\nno\nppm3in.pdb\n1\n    \nplanar\nin\nA,B\n"


def test_f652_a_non_rigid_ppm3_output_aborts(tmp_path):
    _complex(tmp_path / "complex_tleap.pdb")
    with pytest.raises(PreflightError, match="not a rigid copy"):
        mo.orient_with_ppm3(tmp_path / "complex_tleap.pdb", tmp_path,
                            runner=_fake_ppm3(_rot(10), np.zeros(3),
                                              jitter=0.3))


def test_f652_ppm3_without_output_aborts_with_its_log(tmp_path):
    _complex(tmp_path / "complex_tleap.pdb")
    with pytest.raises(PreflightError, match="ppm3.log"):
        mo.orient_with_ppm3(tmp_path / "complex_tleap.pdb", tmp_path,
                            runner=lambda w, i: None)


@pytest.mark.parametrize("orient,pre,want", [
    # F745: the default is ppm3 (it was memembed until 2026-12-17)
    (None, False, "ppm3"), (None, True, "preoriented"),
    ("ppm3", False, "ppm3"), ("memembed", False, "memembed"),
    ("preoriented", False, "preoriented"), ("preoriented", True, "preoriented"),
])
def test_f652_orientation_method_resolution(orient, pre, want):
    a = SimpleNamespace(membrane_orient=orient, membrane_preoriented=pre)
    assert mo.orientation_method(a) == want


@pytest.mark.parametrize("orient", ["ppm3", "memembed"])
def test_f652_explicit_method_wins_over_preoriented_out_loud(orient, caplog):
    """--membrane-preoriented is inherited from state.json and the console
    cannot take it back: the explicit --membrane-orient wins, with a
    warning (review of F652)."""
    a = SimpleNamespace(membrane_orient=orient, membrane_preoriented=True)
    assert mo.orientation_method(a) == orient
    assert "explicit method wins" in caplog.text


def test_f652_unknown_method_aborts():
    with pytest.raises(PreflightError, match="--membrane-orient"):
        mo.orientation_method(SimpleNamespace(membrane_orient="xyz",
                                              membrane_preoriented=False))


def test_f652_cli_accepts_the_three_methods_and_it_is_a_tleap_arg():
    from molechestra.config import parser_actions
    from molechestra.state import STAGE_ARGS
    act = parser_actions()["membrane_orient"]
    assert set(act.choices) == {"memembed", "ppm3", "preoriented"}
    assert act.default is None
    assert "membrane_orient" in STAGE_ARGS["tleap"]


def test_f652_tleap_stage_orients_with_ppm3_and_packs_preoriented(
        tmp_path, monkeypatch):
    """F925: by running the stage (faked), not by reading its source. PPM3
    orients the complex, and what is packed (as pre-oriented) is ITS
    output."""
    from tleap_stage_harness import called, run_membrane

    run = run_membrane(tmp_path / "p", monkeypatch, membrane_orient="ppm3")
    (args, _kw), = called(run, "orient_with_ppm3")
    assert args[0] == run.complex_pdb
    assert run.command["pdb"].name == run.oriented.name
    assert run.command["preoriented"] is True
    assert run.extra["orientation_method"] == "ppm3"
    assert run.extra["ppm3"] == {"by": "ppm3-stand-in"}
    assert run.extra["preoriented"] is False
    # `preoriented`: nobody orients, the complex goes in as it is
    pre = run_membrane(tmp_path / "x", monkeypatch,
                       membrane_orient="preoriented")
    assert not called(pre, "orient_with_ppm3")
    assert not called(pre, "orient_with_memembed")
    assert pre.command["pdb"].name == "complex_tleap.pdb"
    assert pre.command["preoriented"] is True
    assert pre.extra["orientation_method"] == "preoriented"
    assert pre.extra["preoriented"] is True and pre.extra["ppm3"] is None


def test_f652_methods_cites_ppm3_when_it_oriented(tmp_path):
    from molechestra.methods import Data, _text
    st = {"version": 1, "stages": {"tleap": {
        "status": "done", "args": {}, "extra": {
            "membrane": True, "lipids": "POPC", "lipid_ff": "lipid21",
            "phosphorus_per_leaflet": [115, 115], "leaflet_separation": 38.4,
            "prmtop_box": [88.78, 88.78, 90.86], "preoriented": False,
            "orientation_method": "ppm3", "water": "tip3p",
            "protein_ff": "ff14SB"}}}}
    text, cited = _text(Data(tmp_path, st, "en"), "en")
    assert "ppm3" in cited and "memembed" not in cited
    assert "PPM 3.0" in " ".join(text)
