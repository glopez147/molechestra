"""F273: --metal-site-params checked the NAMES (and elements) of the atoms but
not the bonds of the .mol2 against the crystal. Shahrokh et al. 2012, DIOXY
HEM.mol2: by its own coordinates O2A is the carboxylate O of CGD and O1D that
of CGA (the names are swapped against the PDB convention). The names matched
1DZ8, so the site passed, and 'validate' found CGA-O1D at 7.06 A. Now every
heavy-heavy bond of the .mol2 has to be at most s10_validate.MAX_BOND apart
in the crystal.
"""
from __future__ import annotations

import json

import pytest

from molechestra import metal_external as mx
from molechestra import mol2io, pdbio
from molechestra.errors import StageError


@pytest.fixture(autouse=True)
def _elements(monkeypatch):
    monkeypatch.setattr(mx, "type_elements", lambda m: {
        "c": "C", "o": "O", "fe": "FE"})


def _case(tmp_path, swap: bool):
    # crystal: carboxylate CGA with O1A/O2A, CGD with O1D/O2D
    xyz = {"FE": (0.0, 0.0, 0.0), "CGA": (5.0, 0.0, 0.0),
           "O1A": (5.6, 1.0, 0.0), "O2A": (5.6, -1.0, 0.0),
           "CGD": (-5.0, 0.0, 0.0), "O1D": (-5.6, 1.0, 0.0),
           "O2D": (-5.6, -1.0, 0.0)}
    atoms = [pdbio.Atom("HETATM", i, n, "HEM", "A", 1, *p,
                        "FE" if n == "FE" else n[0])
             for i, (n, p) in enumerate(xyz.items(), 1)]
    d = tmp_path / "p"
    d.mkdir()
    names = ["FE", "CGA", "O1A", "O2A", "CGD", "O1D", "O2D"]
    bonds = [(2, 3, "2"), (5, 7, "2")]
    # the swapped file: CGA bonded to O1D, CGD to O2A
    bonds += [(2, 6, "1"), (5, 4, "1")] if swap else [(2, 4, "1"),
                                                     (5, 6, "1")]
    mol2io.write(d / "HEM.mol2", [
        {"id": i, "name": n, "x": 0.0, "y": 0.0, "z": 0.0,
         "type": "fe" if n == "FE" else n[0].lower(),
         "charge": -1.0 if n == "FE" else 0.0}
        for i, n in enumerate(names, 1)], bonds, "HEM")
    (d / "site.json").write_text(json.dumps({
        "name": "t", "citation": "c", "charge": -1, "gaff": "gaff",
        "units": [{"unit": "HEM", "mol2": "HEM.mol2", "from": ["A:1"]}]}))
    return mx.load(d), atoms


def test_f273_swapped_names_are_caught_by_the_bonds(tmp_path):
    m, atoms = _case(tmp_path, swap=True)
    with pytest.raises(StageError, match="CGA-O1D"):
        mx.build_site(m, atoms)


def test_f273_consistent_file_passes(tmp_path):
    m, atoms = _case(tmp_path, swap=False)
    site, _ = mx.build_site(m, atoms)
    assert site.charge == -1
