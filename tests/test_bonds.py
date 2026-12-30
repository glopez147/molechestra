"""F56: inter-residue bonds (disulfides, metal sites) declared in tleap.

tleap `loadpdb` does NOT join two CYX: without an explicit `bond` the prmtop
comes out with the sulphurs unbonded (measured on the GPU station, RTX 5080,
with 1CRN: 0 S-S bonds)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from molechestra import bonds, pdbio
from molechestra.errors import StageError


def _line(serial, name, resname, chain, resseq, x=0.0):
    at = pdbio.Atom("ATOM", serial, name, resname, chain, resseq, x, 0.0, 0.0,
                    name[:1])
    return pdbio.format_atom(at, serial=serial)


def _complex(tmp_path: Path) -> Path:
    """A: ALA1 CYX2 GLY3 CYX4 | B: CYX2 | cofactor A901 | ligand."""
    ls = [_line(1, "CA", "ALA", "A", 1), _line(2, "SG", "CYX", "A", 2),
          _line(3, "CA", "GLY", "A", 3), _line(4, "SG", "CYX", "A", 4),
          "TER",
          _line(5, "SG", "CYX", "B", 2), "TER",
          _line(6, "C1", "NDP", "A", 901), "TER",
          _line(7, "C1", "LIG", "L", 1), "END"]
    f = tmp_path / "complex.pdb"
    f.write_text("\n".join(ls) + "\n", encoding="utf-8")
    return f


def _e(ca, ra, cb, rb, kind="disulfuro"):
    return {"tipo": kind,
            "a": {"chain": ca, "resseq": ra, "icode": "", "resname": "CYX",
                  "atom": "SG"},
            "b": {"chain": cb, "resseq": rb, "icode": "", "resname": "CYX",
                  "atom": "SG"}}


def test_tleap_indices_are_sequential_ignoring_chain(tmp_path):
    idx = bonds.tleap_indices(_complex(tmp_path))
    assert idx[("A", 2, "", "CYX")] == 2
    assert idx[("A", 4, "", "CYX")] == 4
    assert idx[("B", 2, "", "CYX")] == 5        # chain B keeps counting
    assert idx[("L", 1, "", "LIG")] == 7


def test_resolve_and_commands(tmp_path):
    res = bonds.resolve([_e("A", 2, "B", 2), _e("A", 4, "A", 2)],
                           _complex(tmp_path))
    assert bonds.commands(res) == ["bond mol.2.SG mol.5.SG",
                                     "bond mol.4.SG mol.2.SG"]


def test_does_not_declare_the_same_bond_twice(tmp_path):
    """F80: 5CPA with --metal-sites mcpb carried the 138-161 disulfide twice
    (the one from 'protonate' and the one copied from MCPB's SITE_tleap.in) and
    tleap aborted with "1-4: cannot add bond". A repeated pair, in either order,
    goes in once."""
    res = bonds.resolve([_e("A", 2, "A", 4),
                            _e("A", 2, "A", 4, kind="mcpb"),
                            _e("A", 4, "A", 2, kind="mcpb")],
                           _complex(tmp_path))
    assert bonds.commands(res) == ["bond mol.2.SG mol.4.SG"]
    assert res[0]["tipo"] == "disulfuro"            # the first one stays


def test_resolve_aborts_if_the_residue_is_missing(tmp_path):
    with pytest.raises(StageError) as e:
        bonds.resolve([_e("A", 2, "C", 9)], _complex(tmp_path))
    assert "is not in" in str(e.value)


def test_resolve_aborts_if_the_residue_is_ambiguous(tmp_path):
    f = tmp_path / "amb.pdb"
    f.write_text("\n".join([_line(1, "SG", "CYX", "A", 2), "TER",
                            _line(2, "SG", "CYX", "A", 2), "TER",
                            _line(3, "SG", "CYX", "A", 5)]) + "\n",
                 encoding="utf-8")
    with pytest.raises(StageError) as e:
        bonds.resolve([_e("A", 2, "A", 5)], f)
    assert "shows up twice" in str(e.value)


def test_replace_type_neither_duplicates_nor_overwrites_other_types(tmp_path):
    f = tmp_path / "enlaces.json"
    bonds.replace_type(f, "metal", [_e("A", 2, "A", 4)])
    bonds.replace_type(f, "disulfuro", [_e("A", 2, "B", 2)])
    bonds.replace_type(f, "disulfuro", [_e("A", 2, "B", 2)])   # re-run
    kinds = sorted(e["tipo"] for e in bonds.load(f))
    assert kinds == ["disulfuro", "metal"]
    bonds.replace_type(f, "disulfuro", [])
    bonds.replace_type(f, "metal", [])
    assert not f.exists()


def test_tleap_declares_the_bonds_and_keeps_the_mapping(tmp_path):
    from types import SimpleNamespace

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s09_tleap import _bond_commands
    from molechestra.state import State
    work = tmp_path / "w"
    work.mkdir()
    ctx = Ctx(args=SimpleNamespace(), paths=Paths(work), state=State(work),
              work=work)
    _complex(work)
    assert _bond_commands(ctx) == ""                 # no bonds.json
    bonds.replace_type(ctx.paths.bonds_json, "disulfuro",
                            [_e("A", 2, "A", 4)])
    assert _bond_commands(ctx) == "bond mol.2.SG mol.4.SG\n"
    saved = json.loads(ctx.paths.bonds_tleap_json.read_text())
    assert (saved[0]["ia"], saved[0]["ib"]) == (2, 4)


def test_missing_in_topology_detects_the_lost_bond(monkeypatch, tmp_path):
    """With a fake topology: the declared S-S is missing -> it is reported."""
    import sys
    import types

    class _R:
        def __init__(self, idx):
            self.idx = idx

    class _A:
        def __init__(self, ridx, name):
            self.residue, self.name = _R(ridx), name

    class _B:
        def __init__(self, a1, a2):
            self.atom1, self.atom2 = a1, a2

    def _load(*_a, **_k):
        return types.SimpleNamespace(bonds=[_B(_A(1, "SG"), _A(3, "SG"))])

    monkeypatch.setitem(sys.modules, "parmed",
                        types.SimpleNamespace(load_file=_load))
    res = bonds.resolve([_e("A", 2, "A", 4), _e("A", 2, "B", 2)],
                           _complex(tmp_path))
    missing = bonds.missing_in_topology(res, Path("x"), Path("y"))
    assert missing == ["CYXA2@SG-CYXB2@SG"]


def test_tleap_gets_the_complex_numbered_from_1(tmp_path):
    """tleap numbers consecutively from the resseq of the FIRST residue (2GIV starts
    at 4: its residue 34 was mol.37 and the bond failed). It is given a copy with
    the first residue at 1; complex.pdb stays unchanged."""
    from types import SimpleNamespace

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s09_tleap import _complex_for_tleap
    from molechestra.state import State
    work = tmp_path / "w"
    work.mkdir()
    ctx = Ctx(args=SimpleNamespace(), paths=Paths(work), state=State(work),
              work=work)
    f = work / "complex.pdb"
    f.write_text("\n".join([_line(1, "N", "LYS", "A", 4),
                            _line(2, "CA", "LYS", "A", 4),
                            _line(3, "CA", "TYR", "A", 5), "TER",
                            _line(4, "ZN", "ZN3", "M", 9001), "END"]) + "\n",
                 encoding="utf-8")
    before = f.read_text()
    tleap_pdb = _complex_for_tleap(ctx)
    ats = list(pdbio.iter_atoms(work / tleap_pdb))
    assert [a.resseq for a in ats] == [1, 1, 5, 9001]
    assert f.read_text() == before


def test_scan_leap_log_only_looks_at_the_current_run(tmp_path, caplog):
    import logging
    from types import SimpleNamespace

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s09_tleap import _scan_leap_log, _leap_log_size
    from molechestra.state import State
    work = tmp_path / "w"
    work.mkdir()
    ctx = Ctx(args=SimpleNamespace(), paths=Paths(work), state=State(work),
              work=work)
    log = work / "leap.log"
    log.write_text("log started\nUnknown residue: VIEJO\n")
    start = _leap_log_size(ctx)
    with open(log, "a") as f:
        f.write("log started\nCould not find bond parameter for: X - Y\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _scan_leap_log(ctx, start)
    assert "X - Y" in caplog.text and "VIEJO" not in caplog.text
