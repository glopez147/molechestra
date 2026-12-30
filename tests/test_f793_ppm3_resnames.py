"""F793: the input molechestra writes for PPM3 carried AMBER residue names.

`orient_with_ppm3` copied `complex_tleap.pdb` as `ppm3in.pdb`, with the names
the protonation left (HID, HIE, HIP, CYX, CYM, ASH, GLH, LYN). PPM3's residue
library (`packmol_memgen/lib/ppm3/res.lib`, AmberTools 26) has only the
parent residues (RES HIS, CYS, ASP, GLU, LYS; their ionisation is in its own
PKA lines), so PPM3 read every renamed residue as unknown: gaps in the TM
secondary structure, other TM segments, a tilt 5-8 deg away (F792). Only
PPM3's input is renamed; the system keeps its AMBER names.
"""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from molechestra import membrane_orient as mo  # noqa: E402
from molechestra.s02_protonate import VALID_STATES  # noqa: E402

AMBER = ["HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN", "ALA"]
PARENT = ["HIS", "HIS", "HIS", "CYS", "CYS", "ASP", "GLU", "LYS", "ALA"]


def _line(serial, name, resname, chain, resseq, xyz, element, record="ATOM"):
    x, y, z = xyz
    return (f"{record:<6}{serial:5d} {name:<4} {resname:<3} {chain:1}"
            f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            f"          {element:>2}\n")


def _complex(path: Path) -> None:
    """One chain with every AMBER state, a cap and a ligand."""
    rows, s = [], 0
    for i, res in enumerate(AMBER + ["NME"]):
        for j, name in enumerate(("N", "CA", "C", "H")):
            if res == "NME" and name not in ("N", "H"):
                continue
            ang = np.radians(100 * i + 35 * j)
            p = (2.3 * np.cos(ang), 2.3 * np.sin(ang), 1.5 * i + 0.4 * j)
            s += 1
            rows.append(_line(s, name, res, "A", i + 1, p, name[0]))
    rows.append(_line(s + 1, "C1", "LIG", "A", 99, (1, 1, 1), "C",
                      record="HETATM"))
    path.write_text("".join(rows) + "END\n", encoding="utf-8")


def _echo_ppm3(seen: dict):
    """A runner that records the input and writes it back moved by +10 A in z
    (the heavy ATOM records, with the names PPM3 was given)."""
    def run(workdir: Path, inp: Path):
        text = inp.read_text()
        seen["input"] = text
        rows = []
        for ln in text.splitlines():
            if not ln.startswith("ATOM") or ln[12:16].strip().startswith("H"):
                continue
            z = float(ln[46:54]) + 10.0
            rows.append(f"{ln[:46]}{z:8.3f}{ln[54:]}\n")
        (workdir / "ppm3inout.pdb").write_text("".join(rows))
        (workdir / "ppm3.log").write_text(
            "ppm3in.pdb emin=   -36.0 thickn= 25.8+- 1.0 tilt=     8.+-    6.\n")
    return run


def _resnames(text: str, record=("ATOM", "HETATM")) -> list[str]:
    """One name per residue, in file order."""
    out, seen = [], set()
    for ln in text.splitlines():
        if ln.startswith(record) and ln[21:27] not in seen:
            seen.add(ln[21:27])
            out.append(ln[17:20])
    return out


def test_f793_ppm3_input_uses_residue_names_of_its_library(tmp_path):
    _complex(tmp_path / "complex_tleap.pdb")
    seen = {}
    out, info = mo.orient_with_ppm3(tmp_path / "complex_tleap.pdb", tmp_path,
                                    runner=_echo_ppm3(seen))
    assert _resnames(seen["input"]) == PARENT + ["NME", "LIG"]
    assert (tmp_path / mo.PPM3_DIR / "ppm3in.pdb").read_text() == seen["input"]
    # the system keeps its AMBER names, and all of it is moved
    assert _resnames(out.read_text()) == AMBER + ["NME", "LIG"]
    assert info["atoms_matched"] == len(AMBER) * 3 + 1
    assert info["fit_rmsd"] < 0.01
    assert info["ppm3_renamed"] == {"ASH": 1, "CYM": 1, "CYX": 1, "GLH": 1,
                                    "HID": 1, "HIE": 1, "HIP": 1, "LYN": 1}


def test_f793_every_amber_state_of_a_standard_residue_is_mapped():
    """The AMBER states molechestra can write (s02_protonate.VALID_STATES) go to
    their parent residue, and only those."""
    want = {state: parent for parent in ("HIS", "ASP", "GLU", "LYS", "CYS")
            for state in VALID_STATES[parent] if state != parent}
    zaff = {k: v for k, v in mo.PPM3_RESNAME.items() if k not in want}
    assert {k: mo.PPM3_RESNAME[k] for k in want} == want
    # the rest are the ZAFF units of a bonded Zn site (review of F793)
    assert zaff == mo._zaff_parents()


def test_f793_zaff_units_of_a_zinc_site_go_to_their_parent_residue():
    m = mo.PPM3_RESNAME
    assert (m["CY1"], m["HE1"], m["HD1"], m["AP1"], m["HDD"]) == (
        "CYS", "HIS", "HIS", "ASP", "HIS")
    assert "WT1" not in m and "OH1" not in m      # the zinc water


def test_f793_library_residues_are_read_from_its_res_lines(tmp_path):
    lib = tmp_path / "res.lib"
    lib.write_text("RES GLY \nN    3\nRES ASP\nDIP N     1.30\n"
                   "RES AIB Alpha-aminoisobutyric acid\nCA   8\n")
    assert mo.ppm3_library_residues(lib) == {"GLY", "ASP", "AIB"}


def test_f793_residues_outside_the_library_are_reported(tmp_path, caplog,
                                                        monkeypatch):
    lib = tmp_path / "lib" / "res.lib"
    lib.parent.mkdir()
    lib.write_text("".join(f"RES {r} \nN    3\n"
                           for r in ("ALA", "HIS", "CYS", "ASP", "GLU",
                                     "LYS")))
    monkeypatch.setattr(mo, "ppm3_residue_library", lambda: lib)
    _complex(tmp_path / "complex_tleap.pdb")
    caplog.set_level("INFO", logger="molechestra")
    _, info = mo.orient_with_ppm3(tmp_path / "complex_tleap.pdb", tmp_path,
                                  runner=_echo_ppm3({}))
    # the HETATM ligand is not read by PPM3 (deck: no heteroatoms)
    assert info["ppm3_unknown_residues"] == ["NME"]
    assert "NME" in caplog.text and "not in PPM3's residue library" in (
        caplog.text)


def test_f793_installed_library_has_every_parent_residue():
    lib = mo.ppm3_residue_library()
    if lib is None:
        pytest.skip("packmol-memgen (PPM3's res.lib) is not installed")
    names = mo.ppm3_library_residues(lib)
    assert set(mo.PPM3_RESNAME.values()) <= names
    assert not set(mo.PPM3_RESNAME) & names
