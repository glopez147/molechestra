"""F75: 'validate' did not compare the ligand's heavy atoms in the topology
with those of the SMILES. A ligand that had an atom deleted so that it would
parameterise (a case documented in MD agents: DynaMate, arXiv 2512.10034,
removed a Cl) passed every check: the charge compensates and the copy count adds up."""
from pathlib import Path

import pytest

from molechestra import s10_validate as v


def _prmtop(tmp_path: Path, labels, pointers, z) -> Path:
    def block(flag, fmt, vals, width, per_line):
        lines = ["".join(f"{x:<{width}}" if fmt == "a" else f"{x:>{width}}"
                          for x in vals[i:i + per_line])
                  for i in range(0, len(vals), per_line)] or [""]
        return [f"%FLAG {flag}", f"%FORMAT({per_line}{fmt}{width})"] + lines
    txt = ["%VERSION  VERSION_STAMP = V0001.000"]
    txt += block("RESIDUE_LABEL", "a", labels, 4, 20)
    txt += block("RESIDUE_POINTER", "I", pointers, 8, 10)
    txt += block("ATOMIC_NUMBER", "I", z, 8, 10)
    f = tmp_path / "SYS.prmtop"
    f.write_text("\n".join(txt) + "\n")
    return f


# ALA (5 heavy: N CA C O CB + H) and a chlorophenol LIG: C6 Cl O + H
_Z_ALA = [7, 1, 6, 1, 6, 8, 6, 1, 1, 1]
_Z_LIG = [6] * 6 + [17, 8] + [1] * 5


def test_ligand_residue_composition_in_prmtop(tmp_path):
    f = _prmtop(tmp_path, ["ALA", "LIG"], [1, 11], _Z_ALA + _Z_LIG)
    assert v.residue_heavy(f, "LIG") == {"C": 6, "Cl": 1, "O": 1}
    assert v.residue_heavy(f, "XXX") is None


def test_smiles_composition():
    pytest.importorskip("rdkit")
    assert v.smiles_heavy("Oc1ccc(Cl)cc1") == {"C": 6, "Cl": 1, "O": 1}
    # protonation does not change the heavy atoms: the iminium of the IRED project
    assert v.smiles_heavy("C1=[NH+]CCc2c1[nH]c1ccccc21") == {"C": 11, "N": 2}


def test_complete_ligand_reports_no_difference():
    assert v.heavy_difference({"C": 6, "Cl": 1, "O": 1}, {"C": 6, "Cl": 1, "O": 1}) is None


def test_ligand_missing_a_chlorine_is_detected():
    msg = v.heavy_difference({"C": 6, "Cl": 1, "O": 1}, {"C": 6, "O": 1})
    assert msg is not None and "Cl" in msg and "missing" in msg


def test_without_rdkit_no_comparison(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_rdkit(name, *a, **k):
        if name.startswith("rdkit"):
            raise ImportError("no rdkit")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_rdkit)
    assert v.smiles_heavy("Oc1ccc(Cl)cc1") is None
