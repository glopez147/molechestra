"""F363-F367: the water/ion/reserved residue names live in ONE module
(molechestra/resnames.py) and every other module derives its sets from it.

The lists had been copied by hand into ~9 modules and had drifted apart; each
drift that was a real bug has its own regression test here."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import resnames
from molechestra.errors import PreflightError

PKG = Path(__file__).resolve().parent.parent / "molechestra"


# --------------------------------------------------------------------------- #
# The module itself                                                            #
# --------------------------------------------------------------------------- #
def test_bulk_solvent_is_box_water_plus_salt():
    assert resnames.BULK_SOLVENT == resnames.BOX_WATER | resnames.SALT_IONS
    # crystal-only names never reach a prmtop: they are not the ntwprt cut
    assert "DOD" not in resnames.BULK_SOLVENT
    assert "H2O" not in resnames.BULK_SOLVENT
    # crystal metals are solute, not bulk (test_analyze relies on it too)
    assert "ZN" not in resnames.BULK_SOLVENT
    assert "CA" not in resnames.BULK_SOLVENT


def test_helpers():
    for w in ("HOH", "WAT", "DOD", "H2O", "SOL", "TIP3", "T3P", " HOH "):
        assert resnames.is_water(w), w
    assert not resnames.is_water("Na+")
    assert resnames.is_bulk("Li+") and resnames.is_bulk("WAT")
    assert not resnames.is_bulk("DOD") and not resnames.is_bulk("ZN")


def test_every_salt_ion_the_cli_mentions_is_a_salt_ion():
    for ion in ("Na+", "K+", "Cl-", "Li+", "Rb+", "Cs+", "Br-", "I-", "F-"):
        assert ion in resnames.SALT_IONS


# --------------------------------------------------------------------------- #
# F367: nobody defines water/ion lists by hand again                           #
# --------------------------------------------------------------------------- #
def test_f367_old_lists_are_derived_from_resnames():
    from molechestra import crossdock, export, membrane, modres, multilig
    from molechestra import s01_separate, s11_mdinputs
    from molechestra.analysis import constants
    assert s11_mdinputs.BULK_SOLVENT is resnames.BULK_SOLVENT
    assert export.SOLVENT is resnames.BULK_SOLVENT
    assert membrane.SOLVENT is resnames.BULK_SOLVENT
    assert constants.SOLVENT is resnames.BOX_WATER
    assert constants.IONS is resnames.ANALYSIS_IONS
    assert s01_separate.WATER_RESNAMES is resnames.WATER
    assert multilig.RESERVED_RESNAMES is resnames.RESERVED
    assert resnames.WATER <= modres.NON_POLYMER
    assert resnames.WATER <= crossdock.NOT_LIGAND


#: two quoted water names in a row = a hand-written water list
_W = r"""["'](?:HOH|WAT|DOD|H2O|TIP3|T3P|SOL)["']"""
_WATER_LITERAL = re.compile(_W + r"\s*,\s*" + _W)


def test_f367_no_module_writes_a_water_list_by_hand():
    offenders = []
    for py in PKG.rglob("*.py"):
        if py.name == "resnames.py":
            continue
        for n, line in enumerate(py.read_text(encoding="utf-8").splitlines(),
                                 1):
            code = line.split("#", 1)[0]
            if _WATER_LITERAL.search(code):
                offenders.append(f"{py.relative_to(PKG)}:{n}: {line.strip()}")
    assert not offenders, ("water names written by hand; import them from "
                           "molechestra.resnames:\n" + "\n".join(offenders))


# --------------------------------------------------------------------------- #
# F363: export restrained the ions of a non-default salt                      #
# --------------------------------------------------------------------------- #
class _Res(SimpleNamespace):
    pass


def _sub(*names, n_atoms=1):
    return SimpleNamespace(residues=[_Res(name=n) for n in names],
                           atoms=[object()] * n_atoms)


@pytest.mark.parametrize("ion", ["Li+", "Br-", "Cs+", "I-", "F-", "Rb+"])
def test_f363_export_does_not_restrain_non_default_salt_ions(tmp_path, ion):
    from molechestra.export import _restraints
    top = tmp_path / "topol.top"
    top.write_text("[ moleculetype ]\nx\n[ system ]\ny\n")
    system = SimpleNamespace(split=lambda: [(_sub(ion), [0, 1, 2])])
    assert _restraints(tmp_path, top, system, [5.0]) == []
    assert not list(tmp_path.glob("posre_*.itp"))


def test_f363_export_still_restrains_the_solute(tmp_path):
    from molechestra.export import _restraints
    top = tmp_path / "topol.top"
    top.write_text("[ moleculetype ]\nx\n[ system ]\ny\n")
    system = SimpleNamespace(split=lambda: [(_sub("LIG", n_atoms=3), [0])])
    assert len(_restraints(tmp_path, top, system, [5.0])) == 1


# --------------------------------------------------------------------------- #
# F364: membrane packing check did not see a Li+/Br- as a separate molecule    #
# --------------------------------------------------------------------------- #
def _pdb_atom(resname, resseq, *, chain="A", name="C1", elem="C", z=0.0,
              serial=1):
    return ("ATOM  " + f"{serial:>5}" + " " + f"{name:<4}"[:4] + " "
            + f"{resname:<4}"[:4] + chain + f"{resseq:>4}" + " " + "   "
            + f"{0.0:8.3f}{0.0:8.3f}{z:8.3f}" + f"{1.0:6.2f}{0.0:6.2f}"
            + " " * 10 + f"{elem:>2}")


@pytest.mark.parametrize("ion,elem", [("Li+", "LI"), ("Br-", "BR"),
                                      ("Na+", "NA")])
def test_f364_membrane_salt_ion_inside_the_protein_is_a_clash(
        tmp_path, ion, elem):
    pytest.importorskip("numpy")
    from molechestra import membrane
    lines = [_pdb_atom("VAL", 1, name="CA", elem="C", z=0.0),
             _pdb_atom(ion, 900, chain="I", name=ion[:2].upper(), elem=elem,
                       z=1.0, serial=2)]
    pdb = tmp_path / "bilayer.pdb"
    pdb.write_text("\n".join(lines) + "\nEND\n")
    worst, n15, _ = membrane.worst_contact(pdb)
    assert worst == pytest.approx(1.0, abs=0.01)
    assert n15 >= 1


# --------------------------------------------------------------------------- #
# F365: the loop QC counted a DOD water as a heavy atom that can clash         #
# --------------------------------------------------------------------------- #
def _oa(index, symbol, resname):
    return SimpleNamespace(index=index,
                           element=SimpleNamespace(symbol=symbol),
                           residue=SimpleNamespace(name=resname))


def test_f365_loop_clash_check_ignores_every_crystal_water_name():
    from molechestra import loops
    atoms = [_oa(0, "C", "ALA"), _oa(1, "H", "ALA"), _oa(2, "O", "HOH"),
             _oa(3, "O", "DOD"), _oa(4, "O", "H2O"), _oa(5, "O", "WAT"),
             _oa(6, "N", "GLY")]
    assert loops._heavy_for_clashes(atoms) == [0, 6]


# --------------------------------------------------------------------------- #
# F366: --resname of the MAIN ligand was not checked against RESERVED          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["SOL", "WAT", "Na", "T3P", "IOD", "ZN",
                                  "ALA", "DOD"])
def test_f366_reserved_main_resname_is_rejected(name):
    from molechestra import multilig
    args = argparse.Namespace(resname=name)
    with pytest.raises(PreflightError, match="AMBER already uses"):
        multilig.check_main_resname(args)


def test_f366_usual_main_resnames_pass():
    from molechestra import multilig
    for name in (None, "LIG", "SUB", "PEA", "MOL"):
        multilig.check_main_resname(argparse.Namespace(resname=name))


def test_f366_ligprep_aborts_on_a_reserved_main_resname(tmp_path):
    from molechestra.s03_ligprep import ligprep
    args = argparse.Namespace(smiles="CCO", resname="SOL", seed=None,
                              no_check_protonation=True, extra_ligand=None)
    ctx = SimpleNamespace(args=args, paths=None, state=None, work=tmp_path)
    with pytest.raises(PreflightError, match="--resname"):
        ligprep(ctx)


def test_f366_param_aborts_on_a_reserved_main_resname(tmp_path):
    from molechestra.s06_param import param
    args = argparse.Namespace(resname="HOH")
    ctx = SimpleNamespace(args=args, paths=None, state=None, work=tmp_path)
    with pytest.raises(PreflightError, match="--resname"):
        param(ctx)
