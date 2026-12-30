"""F353 / F354: `validate` and the topology.

F353: the net charge was measured with `parmed -p {prmtop.name}` in a script
that runs with cwd = work; with `--prmtop /another/path/SYS.prmtop` and another
SYS.prmtop in work, it measured the wrong file.

F354: the prmtop/inpcrd was loaded with parmed four times in the process (plus
a fifth in the netCharge subprocess): 2.29 s per load on P53110.
"""
from __future__ import annotations

import json
import shutil
import sys
import types
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

FIX = Path(__file__).parent / "fixtures"
TOP = FIX / "restraints_peptide.prmtop"
CRD = FIX / "restraints_peptide.inpcrd"


def _decoy(dst: Path) -> Path:
    """A copy of the fixture prmtop with +1 e on the first atom (in AMBER
    units, 18.2223 per e)."""
    lines = TOP.read_text().splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.startswith("%FLAG CHARGE")) + 2
    first = float(lines[i][:16]) + 18.2223
    lines[i] = f"{first:16.8E}" + lines[i][16:]
    dst.write_text("".join(lines))
    return dst


def _fake_parmed_in_cwd(calls):
    """A run_script that does what `parmed -p NAME` does with cwd = work:
    it opens NAME relative to work."""
    import re

    from molechestra import prmtop as prmtop_io

    def run_script(text, *, work, **_k):
        calls.append(text)
        name = re.search(r"parmed -p (\S+)", text).group(1)
        q = prmtop_io.net_charge(Path(work) / name)
        return SimpleNamespace(stdout=f"The net charge of :* is {q:.4f}\n")
    return run_script


def test_f353_net_charge_measures_the_given_prmtop_not_the_one_in_work(
        tmp_path, monkeypatch):
    from molechestra import s10_validate as v
    from molechestra import shell

    work = tmp_path / "work"
    work.mkdir()
    _decoy(work / "SYS.prmtop")                 # decoy: charge +1
    other = tmp_path / "otra" / "SYS.prmtop"
    other.parent.mkdir()
    shutil.copy(TOP, other)                     # the one asked for: charge ~0
    calls = []
    # if something measures with a subprocess in work again, it measures the decoy
    monkeypatch.setattr(shell, "run_script", _fake_parmed_in_cwd(calls))
    q = v._net_charge(other, v._Topology(other, None))
    assert abs(q) < 1e-3, f"it measured the decoy in work ({q})"
    assert calls == []
    # and the decoy, measured by its path, does give +1: the test discriminates
    assert v._net_charge(work / "SYS.prmtop") == pytest.approx(1.0, abs=1e-3)


# --------------------------------------------------------------------------- #
# F354: a single load                                                         #
# --------------------------------------------------------------------------- #
def _counting_parmed(monkeypatch, st=None, fail=False):
    loads = []

    def load_file(*a, **_k):
        loads.append(a)
        if fail:
            raise ValueError("unreadable")
        return st
    monkeypatch.setitem(sys.modules, "parmed",
                        types.SimpleNamespace(load_file=load_file))
    return loads


def _tiny_structure():
    """A C-N of 1.33 A and its charge: the least the checks walk over."""
    res = SimpleNamespace(name="XXX", number=0, idx=0, atoms=[])
    c = SimpleNamespace(name="C", atomic_number=6, residue=res, idx=0,
                        xx=0.0, xy=0.0, xz=0.0, charge=0.25, bond_partners=[])
    n = SimpleNamespace(name="N", atomic_number=7, residue=res, idx=1,
                        xx=1.33, xy=0.0, xz=0.0, charge=-0.25, bond_partners=[])
    res.atoms = [c, n]
    bond = SimpleNamespace(atom1=c, atom2=n, measure=lambda: 1.33)
    return SimpleNamespace(atoms=[c, n], residues=[res], bonds=[bond])


def test_f354_the_checks_share_one_load(tmp_path, monkeypatch):
    from molechestra import s10_validate as v

    loads = _counting_parmed(monkeypatch, _tiny_structure())
    top = v._Topology(tmp_path / "x.prmtop", tmp_path / "x.inpcrd")
    assert v._net_charge(tmp_path / "x.prmtop", top) == 0.0
    assert v._stretched_bonds(top.prmtop, top.inpcrd, {}, top=top) == []
    assert v._collapsed_bonds(top.prmtop, top.inpcrd, {}, top=top) == []
    assert v._protein_geometry(top.prmtop, top.inpcrd, {}, top=top)["d"] == []
    bj = tmp_path / "bonds_tleap.json"
    bj.write_text(json.dumps([{"ia": 1, "ib": 1, "a": {"atom": "C"},
                               "b": {"atom": "N"}}]))
    ctx = SimpleNamespace(paths=SimpleNamespace(bonds_tleap_json=bj))
    assert v._missing_declared_bonds(ctx, top.prmtop, top.inpcrd,
                                     top=top) == []
    assert len(loads) == 1


def test_f354_a_failed_load_is_not_retried_and_nothing_counts_as_checked(
        tmp_path, monkeypatch, caplog):
    """F104: "could not be verified" is None, not [] ("there are none"). Before,
    `_collapsed_bonds` returned [] in that case. And the net charge falls back to
    the sum of %FLAG CHARGE of the SAME prmtop, with a warning (scientific
    review)."""
    from molechestra import prmtop as prmtop_io
    from molechestra import s10_validate as v

    loads = _counting_parmed(monkeypatch, fail=True)
    top = v._Topology(TOP, CRD)
    assert v._stretched_bonds(TOP, CRD, {}, top=top) is None
    assert v._collapsed_bonds(TOP, CRD, {}, top=top) is None
    assert v._protein_geometry(TOP, CRD, {}, top=top) is None
    assert v._net_charge(TOP, top) == prmtop_io.net_charge(TOP)
    assert "sum of CHARGE" in caplog.text
    assert len(loads) == 1
    assert "unreadable" in top.error


def test_f354_without_parmed_collapsed_bonds_is_not_checked(tmp_path,
                                                             monkeypatch):
    import builtins

    from molechestra import s10_validate as v
    real = builtins.__import__

    def without_parmed(name, *a, **k):
        if name == "parmed":
            raise ImportError("no parmed")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", without_parmed)
    top = v._Topology(TOP, CRD)
    assert v._collapsed_bonds(TOP, CRD, top=top) is None
    assert top.no_parmed


# --------------------------------------------------------------------------- #
# with the real parmed                                                        #
# --------------------------------------------------------------------------- #
def test_f354_net_charge_is_the_number_netcharge_printed(tmp_path):
    """The sum over the Structure is EXACTLY what `parmed -p X <<< netCharge`
    used to print ('%.4f' of the sum of atom.charge), and it is within
    < 5e-5 e (half a digit of the rounding to 4 decimals) of the sum of
    %FLAG CHARGE / 18.2223."""
    pmd = pytest.importorskip("parmed")
    from parmed.tools import netCharge

    from molechestra import prmtop as prmtop_io
    from molechestra import s10_validate as v

    printed = str(netCharge(pmd.load_file(str(TOP))))
    old = float(printed.split(" is ")[1])
    for top in (v._Topology(TOP, CRD), v._Topology(TOP, None)):
        assert v._net_charge(TOP, top) == old
    assert abs(v._net_charge(TOP) - prmtop_io.net_charge(TOP)) <= 5e-5
    # and with a charge: the +1 e decoy
    decoy = _decoy(tmp_path / "decoy.prmtop")
    assert v._net_charge(decoy) == float(
        str(netCharge(pmd.load_file(str(decoy)))).split(" is ")[1])
    assert v._net_charge(decoy) == pytest.approx(1.0, abs=5e-5)


def test_f354_validate_reads_the_topology_once(tmp_path, monkeypatch):
    """End to end: `validate` on the fixture peptide calls `pmd.load_file`
    exactly once (before, 4 + the subprocess)."""
    pmd = pytest.importorskip("parmed")
    from molechestra import s10_validate as v
    from molechestra.errors import ValidationError

    real = pmd.load_file
    loads = []

    def spy(*a, **k):
        loads.append(a)
        return real(*a, **k)
    monkeypatch.setattr(pmd, "load_file", spy)
    bj = tmp_path / "bonds_tleap.json"
    bj.write_text(json.dumps([{"ia": 1, "ib": 2, "a": {"atom": "C"},
                               "b": {"atom": "N"}}]))
    vj = tmp_path / "validation.json"
    ctx = SimpleNamespace(
        args=Namespace(prmtop=str(TOP), inpcrd=str(CRD), resname="LIG",
                       salt_mM=None, no_ligand=True),
        paths=SimpleNamespace(complex_pdb=tmp_path / "no.pdb",
                              validation_json=vj, bonds_tleap_json=bj,
                              cof_chains_json=lambda: tmp_path / "no.json"),
        state=SimpleNamespace(data={}, record=lambda *a, **k: None),
        work=tmp_path)
    try:
        v.validate(ctx)
    except ValidationError:
        pass                    # the peptide is not a complete system
    rep = json.loads(vj.read_text())
    # load_file(prmtop, inpcrd) calls itself to read the inpcrd: what counts
    # is how many times the topology was read
    assert [a for a in loads if a[0] == str(TOP)] == [(str(TOP), str(CRD))]
    assert rep["stretched_bonds"] == [] and rep["collapsed_bonds"] == []
    assert rep["net_charge"] == v._net_charge(TOP)
