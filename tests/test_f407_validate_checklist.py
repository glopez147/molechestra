"""F407: `validate` was a single 318-line function with cyclomatic complexity
74 (measured with tools of the `arquitecto-python` skill, 2026-11-26): the worst
in the package after `metalsites.detect`.

Splitting it cannot change what it measures, which error it gives nor in which
ORDER, because that text is what somebody reads at 2 a.m. before throwing away a
GPU run, and `validation.json` is what the methods section is written from.

The first test freezes exactly that (it passed before the split and has to keep
passing); the second one asks for the new structure: a list of checks instead of
a block of 74 branches.
"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import s10_validate as v
from molechestra.errors import ValidationError

FIX = Path(__file__).parent / "fixtures"
TOP = FIX / "restraints_peptide.prmtop"
CRD = FIX / "restraints_peptide.inpcrd"

#: the 6 failures, in the order `validate` gives them
EXPECTED_ERRORS = [
    "net charge != 0 (it is 1.0000)",
    "NATOM prmtop (50) != inpcrd (49)",
    "extra ligand ETH=0 residue(s) in the topology, expected exactly 1 "
    "(it was asked for with --extra-ligand)",
    "ligand copies LIG=0 != expected 1",
    "the system uses the 12-6-4 on :ZN but the prmtop does not carry "
    "LENNARD_JONES_CCOEF: those are the LJ of the 12-6-4 without its C4 term "
    "(F105). Run 'tleap' again.",
    "cofactor copies NPH=0 != expected 1",
]

#: validation.json as it is written when it aborts (F107: complete, and before
#: raising). The paths are replaced because they are of the tmp dir.
EXPECTED_REPORT = {
    "c4_mask": ":ZN",
    "collapsed_bonds": None,
    "counts": {"Cl-": 0, "LIG": 0, "NPH": 0, "Na+": 0, "WAT": 0},
    "crystal_water_residues": [],
    "declared_bonds_missing": [],
    "expected_cof": 1,
    "expected_lig": 1,
    "geometry": None,
    "h_bonds_without_shake": [],
    "h_multiple_bonds": [],
    "h_too_many_per_heavy": [],
    "hmr_atoms": 0,
    "hmr_declared": False,
    "hmr_in_prmtop": False,
    "inpcrd": "<inpcrd>",
    "natom_inpcrd": 49,
    "natom_prmtop": 50,
    "no_ligand": False,
    "periodic_image": None,
    "prmtop": "<prmtop>",
    "salt_anion": "Cl-",
    "salt_cation": "Na+",
    "salt_conc_mM": 0.0,
    "salt_requested_mM": 0,
    "salt_warning": None,
    # F881: None, not [], because without parmed nothing could be measured
    # (F104/F354). The peptide-bond lengths of the same finding travel inside
    # "geometry", which is None here for the same reason.
    "strained_bonds": None,
    "stretched_bonds": None,
    "total_mass": 359.39,
}


def _decoy(dst: Path) -> Path:
    """The fixture prmtop with +1 e on the first atom (AMBER units: 18.2223)."""
    lines = TOP.read_text().splitlines(keepends=True)
    i = next(k for k, line in enumerate(lines)
             if line.startswith("%FLAG CHARGE")) + 2
    first = float(lines[i][:16]) + 18.2223
    lines[i] = f"{first:16.8E}" + lines[i][16:]
    dst.write_text("".join(lines))
    return dst


def _ctx(tmp_path: Path):
    """A system that fails SIX checks at once: charge +1, NATOM that does not
    match, an --extra-ligand that is not in the topology, no ligand, 12-6-4
    without C4 and a cofactor that is not there."""
    prmtop = _decoy(tmp_path / "SYS.prmtop")
    crd_lines = CRD.read_text().splitlines(keepends=True)
    crd_lines[1] = "    49\n"
    inpcrd = tmp_path / "SYS.inpcrd"
    inpcrd.write_text("".join(crd_lines))
    state = {"meta": {},
             "stages": {"tleap": {"extra": {"ion_model": "1264",
                                            "c4_mask": ":ZN"}},
                        "separate": {"extra": {"cofactor_chains": ["A"]}}}}
    return SimpleNamespace(
        args=Namespace(prmtop=str(prmtop), inpcrd=str(inpcrd), resname="LIG",
                       salt_mM=0, no_ligand=False, extra_ligand=["CCO:ETH"]),
        paths=SimpleNamespace(complex_pdb=tmp_path / "no.pdb",
                              validation_json=tmp_path / "validation.json",
                              bonds_tleap_json=tmp_path / "none.json",
                              crystal_waters_json=tmp_path / "xtal.json",
                              cof_chains_json=lambda: tmp_path / "no.json"),
        state=SimpleNamespace(data=state, record=lambda *a, **k: None),
        work=tmp_path)


def test_f407_the_failures_and_the_report_do_not_change(tmp_path):
    ctx = _ctx(tmp_path)
    with pytest.raises(ValidationError) as e:
        v.validate(ctx)
    head, _, body = str(e.value).partition("\n  - ")
    assert head == "[validate] validation failures:"
    assert body.split("\n  - ") == EXPECTED_ERRORS

    report = json.loads(ctx.paths.validation_json.read_text())
    assert report.pop("net_charge") == pytest.approx(1.0, abs=5e-5)
    report["prmtop"], report["inpcrd"] = "<prmtop>", "<inpcrd>"
    assert report == EXPECTED_REPORT


def test_f407_validate_is_a_list_of_checks():
    """Each check is a function of the `Scan` that returns its failures, and
    `validate` goes through the list instead of 74 branches in a row."""
    import inspect

    # the 13 names, IN ORDER. Nailed down one by one because the review of
    # F407 measured that taking `_check_ligand_composition` out of the list
    # left the whole suite green: after the split, deleting the chemistry
    # check of the ligand (F75) is a ONE-LINE edit.
    assert [c.__name__ for c in v.CHECKS] == [
        "_check_net_charge",
        "_check_natom",
        "_check_extra_ligands",
        "_check_ligand_copies",
        "_check_c4",
        "_check_stretched_bonds",
        "_check_collapsed_bonds",
        "_check_strained_bonds",
        "_check_geometry",
        "_check_shake",
        "_check_declared_bonds",
        "_check_ligand_composition",
        "_check_cofactor_copies",
    ]
    for check in v.CHECKS:
        assert callable(check), check
        params = list(inspect.signature(check).parameters)
        assert params == ["s"], f"{check.__name__}{params}"
        assert check.__doc__, f"{check.__name__} without a docstring"
    # no two with the same name (the report says which one failed)
    names = [c.__name__ for c in v.CHECKS]
    assert len(set(names)) == len(names)

    # F925: the length is measured on the compiled code (`co_lines`), not on
    # the file re-read through linecache, which `inspect.getsource` does
    code = v.validate.__code__
    last = max(line for *_, line in code.co_lines() if line)
    assert last - code.co_firstlineno < 60, "validate is a block again"


def _probe_validate(tmp_path, monkeypatch, checks):
    """`validate` on a stand-in scan, with `checks` as the list."""
    seen = {"recorded": None}
    s = SimpleNamespace(
        report={"crystal_water_residues": []}, prmtop=tmp_path / "x.prmtop",
        inpcrd=tmp_path / "x.inpcrd",
        p=SimpleNamespace(validation_json=tmp_path / "validation.json",
                          crystal_waters_json=tmp_path / "xtal.json"))
    monkeypatch.setattr(v, "scan", lambda ctx: s)
    monkeypatch.setattr(v, "_log_summary", lambda s: None)
    monkeypatch.setattr(v, "_check_leaflets", lambda s: None)
    monkeypatch.setattr(v, "CHECKS", checks)
    ctx = SimpleNamespace(state=SimpleNamespace(
        record=lambda stage, **k: seen.update(recorded=(stage, k))))
    return ctx, seen


def test_f407_validate_goes_through_the_list_and_writes_before_aborting(
        tmp_path, monkeypatch):
    """F925: by behaviour, not by reading `validate`. Every check of the list
    runs (whatever is in it), the report gets what they measured, and
    validation.json is written COMPLETE before aborting (F107)."""
    ran = []

    def first(s):
        ran.append("first")
        s.report["first_key"] = 1
        return ["first failed"]

    def second(s):
        ran.append("second")
        s.report["second_key"] = 2
        return []

    def third(s):
        ran.append("third")
        return ["third failed"]

    ctx, seen = _probe_validate(tmp_path, monkeypatch, [first, second, third])
    with pytest.raises(ValidationError) as e:
        v.validate(ctx)
    assert ran == ["first", "second", "third"]
    assert str(e.value).split("\n  - ")[1:] == ["first failed",
                                                "third failed"]
    report = json.loads((tmp_path / "validation.json").read_text())
    assert report["first_key"] == 1 and report["second_key"] == 2
    assert seen["recorded"] is None          # a failed validate records nothing

    # all passing: the same report is written and recorded
    ctx, seen = _probe_validate(tmp_path, monkeypatch, [second])
    v.validate(ctx)
    stage, kw = seen["recorded"]
    assert stage == "validate" and kw["extra"]["second_key"] == 2
    assert json.loads((tmp_path / "validation.json").read_text()) == \
        kw["extra"]


def test_f407_a_check_that_passes_returns_an_empty_list(tmp_path):
    """The contract: ALWAYS a list, never None. A check that lost its `return`
    in a branch would report "it passed" without a sound."""
    ctx = _ctx(tmp_path)
    s = v.scan(ctx)
    for check in v.CHECKS:
        out = check(s)
        assert isinstance(out, list), check.__name__
        for item in out:
            assert isinstance(item, str) and item


def test_f407_a_ligand_that_is_not_the_one_of_its_smiles_is_caught(tmp_path):
    """F75 wired end to end: the check that compares the ligand of the topology
    with the molecule of the SMILES was the only one of the 12 that could be
    taken out of CHECKS with the whole suite staying green (review of F407).

    The topology carries a chlorophenol (C6 Cl O) and the SMILES of state.json
    says phenol: a chlorine that disappears so that it would parameterise.
    """
    import dataclasses

    pytest.importorskip("rdkit")
    ctx = _ctx(tmp_path)
    ctx.state.data["meta"]["ligand_smiles"] = "Oc1ccccc1"       # no chlorine

    def with_ligand():
        """The measured system, but with a chlorophenol as its LIG. The ligand
        lives in its own prmtop (the fixture is a peptide): only
        RESIDUE_LABEL / RESIDUE_POINTER / ATOMIC_NUMBER are read from it."""
        s = v.scan(ctx)
        return dataclasses.replace(s, prmtop=_chlorophenol(tmp_path),
                                   counts={**s.counts, "LIG": 1})

    s = with_ligand()
    out = v._check_ligand_composition(s)
    assert len(out) == 1 and "not the molecule of the SMILES" in out[0]
    assert "1 Cl too many" in out[0]
    assert s.report["ligand_heavy_atoms"] == {
        "smiles": {"C": 6, "O": 1}, "prmtop": {"C": 6, "Cl": 1, "O": 1}}
    # and with the right SMILES it keeps quiet
    ctx.state.data["meta"]["ligand_smiles"] = "Oc1ccc(Cl)cc1"
    assert v._check_ligand_composition(with_ligand()) == []


def _chlorophenol(tmp_path: Path) -> Path:
    """A prmtop whose only residue LIG is a chlorophenol (C6 Cl O + 5 H)."""
    def block(flag, fmt, vals, width, per_line):
        lines = ["".join(f"{x:<{width}}" if fmt == "a" else f"{x:>{width}}"
                         for x in vals[i:i + per_line])
                 for i in range(0, len(vals), per_line)] or [""]
        return [f"%FLAG {flag}", f"%FORMAT({per_line}{fmt}{width})"] + lines

    z = [6] * 6 + [17, 8] + [1] * 5
    txt = ["%VERSION  VERSION_STAMP = V0001.000"]
    txt += block("RESIDUE_LABEL", "a", ["LIG"], 4, 20)
    txt += block("RESIDUE_POINTER", "I", [1], 8, 10)
    txt += block("ATOMIC_NUMBER", "I", z, 8, 10)
    f = tmp_path / "LIG.prmtop"
    f.write_text("\n".join(txt) + "\n")
    return f
