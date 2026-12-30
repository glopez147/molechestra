"""Pins the Karplus conventions of analyse_nmr.py (F164).

It does NOT reproduce the static control of 1UBQ (0.745 Hz): the experimental
tables are not redistributed (ACS SI). It pins what the F164 refit left verified
and what that number depends on: the cited coefficients, the sign of the
dihedral (IUPAC convention), the relation th = phi - 60 and the arithmetic of
the 'control' subcommand (parser + exclusion + rms). If any of those pieces
changes, the measured 0.745 Hz is no longer comparable.
"""
import importlib.util
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "tools" / "validation" / "nmr" / "analyse_nmr.py"
    spec = importlib.util.spec_from_file_location("analizar_rmn", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _four_points(t_deg):
    """p0,p1,p2,p3 with exact dihedral t_deg (axis b1 = +x)."""
    t = math.radians(t_deg)
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([1.5, 0.0, 0.0])
    p0 = p1 + np.array([-0.5, 1.0, 0.0])
    p3 = p2 + np.array([0.5, math.cos(t), math.sin(t)])
    return p0, p1, p2, p3


def test_karplus_coefficients_are_the_cited_ones():
    # Vogeli, Data in Brief 5:99 (2015) / JACS 129:9377 (2007) and Wang & Bax,
    # JACS 118:2483 (1996) Table 1 (NMR/X-ray and X-ray). See the P7 README.
    assert _module().KARPLUS == {
        "vogeli2007": (8.754, -1.222, 0.111),
        "wangbax1996": (6.98, -1.38, 1.72),
        "wangbax1996_xray": (6.64, -1.43, 1.86),
    }


def test_dihedral_follows_the_iupac_sign():
    d = _module().dihedral
    for t in (0.0, 60.0, -60.0, 120.0, -120.0, 179.0):
        p0, p1, p2, p3 = _four_points(t)
        assert d(p0, p1, p2, p3) == pytest.approx(t, abs=1e-6)


def test_karplus_uses_theta_equal_to_phi_minus_60():
    m = _module()
    A, B, C = m.KARPLUS["vogeli2007"]
    assert float(m.karplus(60.0, "vogeli2007")) == pytest.approx(A + B + C)    # th = 0
    assert float(m.karplus(-120.0, "vogeli2007")) == pytest.approx(A - B + C)  # th = -180
    assert float(m.karplus(150.0, "vogeli2007")) == pytest.approx(C, abs=1e-9)  # th = 90


def test_phi_per_residue_takes_the_C_of_the_previous_residue():
    m = _module()
    p0, p1, p2, p3 = _four_points(-57.0)
    at = [(1, "MET", "C", *p0), (2, "GLN", "N", *p1),
          (2, "GLN", "CA", *p2), (2, "GLN", "C", *p3)]
    xyz = np.array([[a[3:6] for a in at]])
    phis = m.phi_per_residue(at, xyz)
    assert list(phis) == [2]            # residue 1 has no C from a previous one
    assert float(phis[2][0]) == pytest.approx(-57.0, abs=1e-6)


def test_control_computes_the_rms_and_honours_exclude(tmp_path, capsys):
    """Arithmetic of the 'control' subcommand with synthetic data of known rms."""
    m = _module()
    p0, p1, p2, p3 = _four_points(-60.0)
    lines = []
    for i, (resid, resn, at, xyz) in enumerate(
            [(1, "MET", "C", p0), (2, "GLN", "N", p1),
             (2, "GLN", "CA", p2), (2, "GLN", "C", p3)]):
        lines.append("ATOM  %5d  %-3s %3s A%4d    %8.3f%8.3f%8.3f" %
                      (i + 1, at, resn, resid, xyz[0], xyz[1], xyz[2]))
    pdb = tmp_path / "mini.pdb"
    pdb.write_text("\n".join(lines) + "\n")

    jcalc = float(m.karplus(-60.0, "vogeli2007"))
    exp = tmp_path / "exp.tsv"
    exp.write_text("# synthetic\nresid\tresname\tJ_exp\n"
                   f"2\tGLN\t{jcalc - 0.5:.3f}\n", encoding="utf-8")

    a = m.argparse.Namespace(pdb=pdb, exp=exp, karplus="vogeli2007",
                             exclude="", detail=0)
    m.control(a)
    assert "rms(Jcalc-Jexp) = 0.500 Hz, n=1" in capsys.readouterr().out

    a.exclude = "2"
    m.control(a)                     # the only residue is excluded
    assert "n=0" in capsys.readouterr().out
