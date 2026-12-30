"""F502: the published packages of the NAD family had no atom map.

Only `nadph-ryde` carried one. `nadp-ryde`, `nadh-ryde` and `nad-ryde` use
units of the same origin (Ryde), whose atom names are NOT those of the PDB, and
without a map `assemble` assumes the identity: that is what killed the 1RA2
preparation of 2026-12-06 in the second tleap pass (F501).

What is checked here is the correspondence itself, which is what makes the fix
defensible: the prep column of each map has to be EXACTLY the heavy atoms of
the unit it is declared for.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from molechestra.s08_assemble import _parse_map, unit_atom_names

BASE = Path(__file__).resolve().parents[1] / "molechestra" / "cofactors"
INDEX = json.loads((BASE / "published" / "index.json").read_text(
    encoding="utf-8"))

#: the four atoms of the 2'-phosphate that NADP(H) has and NAD(H) does not.
#: Measured on the CCD definitions of NAP/NDP (48 heavy atoms) against those of
#: NAD/NAI (44), 2026-12-06.
PHOSPHATE_2P = {"P2B", "O1X", "O2X", "O3X"}


def _packages_with_prep():
    for p in INDEX["packages"]:
        prep = (p.get("files") or {}).get("prep")
        if prep:
            yield p, BASE / "published" / prep


def _heavy(unit_names):
    return {n for n in unit_names if not n.upper().startswith("H")}


@pytest.mark.parametrize("name", ["nadph-ryde", "nadp-ryde", "nadh-ryde",
                                  "nad-ryde"])
def test_f502_every_nad_family_package_declares_a_map(name):
    pkg = next(p for p in INDEX["packages"] if p["name"] == name)
    assert (pkg.get("files") or {}).get("map"), (
        f"{name} has no map: its unit carries Ryde's names and the structure "
        "carries the PDB's, so `assemble` would assume the identity")


def test_f502_each_map_covers_exactly_the_heavy_atoms_of_its_unit():
    """The guard that catches the next package as well."""
    seen = 0
    for pkg, prep in _packages_with_prep():
        rel = (pkg.get("files") or {}).get("map")
        if not rel:
            continue
        mp = (BASE / "published" / rel).resolve()
        assert mp.exists(), f"{pkg['name']}: {rel} does not exist"
        prep_side = {a for a, _ in _parse_map(mp)}
        heavy = _heavy(unit_atom_names(prep, pkg["lib_resname"]))
        assert heavy, f"{pkg['name']}: the unit {pkg['lib_resname']} was unreadable"
        assert prep_side == heavy, (
            f"{pkg['name']}: the map and the unit {pkg['lib_resname']} do not "
            f"match. Only in the map: {sorted(prep_side - heavy)}; only in "
            f"the unit: {sorted(heavy - prep_side)}")
        seen += 1
    assert seen >= 4


def test_f502_the_nad_map_is_the_nadph_one_without_the_2p_phosphate():
    """NAD(H) is NADP(H) without the 2'-phosphate: the correspondence of the
    other 44 atoms is the same one, and it is not retyped by hand."""
    full = _parse_map(BASE / "nadph.map")
    short = _parse_map(BASE / "nad.map")
    assert len(full) == 48 and len(short) == 44
    assert {b for _, b in full} - {b for _, b in short} == PHOSPHATE_2P
    assert [pair for pair in full if pair[1] not in PHOSPHATE_2P] == short
