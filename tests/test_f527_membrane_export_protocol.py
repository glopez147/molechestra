"""F527: `export` did not know the membrane protocol of md-inputs (F520).

F521/F525/F511 changed what md-inputs writes for a `--membrane` system: 10 A
cutoff in heat/eq/md (`MEMBRANE_CUT`), a 5 ps NVT heating 0 -> 100 K with the
rise to T in eq1 (`MEMBRANE_HEAT_*`, `MEMBRANE_NPT_RAMP_PS`), Berendsen taup
1.0 (`MEMBRANE_TAUP`) and lipids held only in mini1/mini2
(`MINI_LIPIDS_FREE`). The export kept the water protocol: 0.9 nm cutoff, the
generic heating ramp (100 -> T in 10 % of a 5 ps heat = 0.5 ps, exactly what
F521 rejected) and every lipid restrained in every stage.

What is protected: the export of a bilayer reads those values from the same
constants / state.json keys md-inputs writes (never a duplicated number), a
water system is unchanged, and the README no longer says the AMBER inputs
do not apply the 10 A (F393/F525).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from molechestra import s11_mdinputs as md

#: what md-inputs records for a membrane after F520 (F521/F525 keys)
F520_EXTRA = {"membrane": True, "ntp": 3, "barostat": "berendsen",
              "temp": 303.0, "dt_ps": 0.002, "eq_stages": [5.0, 0.0],
              "eq_ps": 500.0, "heat_ps": md.MEMBRANE_HEAT_PS,
              "cut": md.MEMBRANE_CUT, "taup_eq": md.MEMBRANE_TAUP,
              "taup_md": md.MEMBRANE_TAUP, "skinnb": md.MEMBRANE_SKINNB,
              "heat_from_K": md.MEMBRANE_HEAT_FROM,
              "heat_to_K": md.MEMBRANE_HEAT_TO,
              "eq1_ramp_ps": md.MEMBRANE_NPT_RAMP_PS}


def _ctx(tmp_path, **extra):
    import argparse

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    base = {"output": str(tmp_path), "format": None, "export_dir": None,
            "prmtop": None, "inpcrd": None, "system_name": None}
    base.update(extra)
    return Ctx(args=argparse.Namespace(**base), paths=Paths(tmp_path),
               state=State(tmp_path), work=tmp_path)


def _system(tmp_path, md_extra=None, tleap_extra=None):
    fx = Path(__file__).parent / "fixtures"
    (tmp_path / "SYS.prmtop").write_bytes(
        (fx / "restraints_peptide.prmtop").read_bytes())
    (tmp_path / "SYS.inpcrd").write_bytes(
        (fx / "restraints_peptide.inpcrd").read_bytes())
    stages = {}
    if md_extra is not None:
        stages["md-inputs"] = {"extra": md_extra}
    if tleap_extra is not None:
        stages["tleap"] = {"extra": tleap_extra}
    (tmp_path / "state.json").write_text(json.dumps({"version": 1,
                                                      "stages": stages}))
    return tmp_path


def _lipid(monkeypatch, tmp_path):
    """Declare one residue of the peptide fixture a Lipid21 residue (the
    F491 trick): the lipid paths run on a real prmtop."""
    from molechestra import membrane
    from molechestra import prmtop as prmtop_io

    res = prmtop_io.residue_labels(tmp_path / "SYS.prmtop")[1]
    monkeypatch.setattr(membrane, "lipid_residues",
                        lambda lib=None: frozenset({res}))
    return res


def _norm(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if ln.startswith(";") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# --------------------------------------------------------------------------- #
# The protocol                                                                 #
# --------------------------------------------------------------------------- #
def test_f527_protocol_of_a_membrane_comes_from_md_inputs(tmp_path):
    from molechestra.export import _protocol

    _system(tmp_path, md_extra=F520_EXTRA)
    p = _protocol(_ctx(tmp_path), membrane=True)
    assert p["cutoff_nm"] == pytest.approx(md.MEMBRANE_CUT / 10)
    assert p["min_cutoff_nm"] == pytest.approx(md.DEFAULT_CUT / 10)
    assert p["heat_from"] == md.MEMBRANE_HEAT_FROM
    assert p["heat_to"] == md.MEMBRANE_HEAT_TO
    assert p["heat_steps"] == round(md.MEMBRANE_HEAT_PS / 0.002)
    assert p["eq1_ramp_steps"] == round(md.MEMBRANE_NPT_RAMP_PS / 0.002)
    assert p["taup"] == md.MEMBRANE_TAUP


def test_f527_membrane_without_md_inputs_uses_the_membrane_constants(tmp_path):
    from molechestra.export import _protocol

    _system(tmp_path, tleap_extra={"membrane": True})
    p = _protocol(_ctx(tmp_path), membrane=True)
    assert p["cutoff_nm"] == pytest.approx(md.MEMBRANE_CUT / 10)
    assert p["heat_steps"] == round(md.MEMBRANE_HEAT_PS / md.DEFAULT_DT_PS)
    assert p["heat_from"] == md.MEMBRANE_HEAT_FROM
    eq_steps = p["eq_steps"]
    assert p["eq1_ramp_steps"] == min(
        round(md.MEMBRANE_NPT_RAMP_PS / md.DEFAULT_DT_PS), eq_steps)


def test_f527_water_protocol_is_unchanged(tmp_path):
    from molechestra.export import _protocol

    _system(tmp_path, md_extra={"membrane": False, "ntp": 1, "cut": 9.0})
    p = _protocol(_ctx(tmp_path), membrane=False)
    assert p["cutoff_nm"] == pytest.approx(md.DEFAULT_CUT / 10)
    assert p["min_cutoff_nm"] == p["cutoff_nm"]
    assert p["eq1_ramp_steps"] == 0
    assert p["heat_from"] == 100.0


def test_f530_membrane_md_inputs_before_f520_aborts(tmp_path):
    """F530 (scientific review of F527): a membrane md-inputs without the
    F520 keys wrote cut=9.0 and the generic heating. Exporting the current
    protocol would leave a README that says "as md-inputs writes it" while
    the AMBER .in say something else: it aborts and says how to fix it."""
    from molechestra.errors import PreflightError
    from molechestra.export import _protocol

    _system(tmp_path, md_extra={"membrane": True, "ntp": 3, "heat_ps": 100.0})
    with pytest.raises(PreflightError, match="md-inputs --membrane"):
        _protocol(_ctx(tmp_path), membrane=True)


def test_f530_bilayer_with_md_inputs_without_membrane_aborts(tmp_path):
    """F530: md-inputs ran WITHOUT --membrane on a bilayer (generic heating,
    lipids always held, 9 A): the export would write a hybrid. It aborts."""
    from molechestra.errors import PreflightError
    from molechestra.export import _protocol

    _system(tmp_path, md_extra={"membrane": False, "ntp": 1, "cut": 9.0,
                                "heat_ps": 100.0, "heat_from_K": 100.0,
                                "heat_to_K": 300.0, "eq1_ramp_ps": None},
            tleap_extra={"membrane": True})
    with pytest.raises(PreflightError, match="md-inputs --membrane"):
        _protocol(_ctx(tmp_path), membrane=True)


def test_f532_mini_cutoff_comes_from_the_constant(tmp_path):
    """F532: mini.in.tmpl carried cut=9.0 as a literal and the export read
    DEFAULT_CUT: one source now."""
    txt = (md.TEMPLATES / "mini.in.tmpl").read_text(encoding="utf-8")
    assert "cut={cut}" in txt and "cut=9.0" not in txt


# --------------------------------------------------------------------------- #
# OpenMM                                                                       #
# --------------------------------------------------------------------------- #
def test_f527_openmm_membrane_heating_and_cutoff(tmp_path, monkeypatch):
    from molechestra.export import export

    _system(tmp_path, md_extra=F520_EXTRA)
    _lipid(monkeypatch, tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    compile(s, "run_md.py", "exec")
    assert f"CUTOFF = {md.MEMBRANE_CUT / 10!r} * unit.nanometer" in s
    assert f"MIN_CUTOFF = {md.DEFAULT_CUT / 10!r} * unit.nanometer" in s
    # the cutoff is switched after the minimisations, before the heating
    assert s.index("set_cutoff(sim, system, CUTOFF)") < s.index("# ---- heating")
    # NOT the generic 100 -> T in 10 % (0.5 ps on a 5 ps heat)
    assert "HEAT_STEPS // 10" not in s
    assert f"HEAT_FROM = {md.MEMBRANE_HEAT_FROM!r}" in s
    assert f"HEAT_TO = {md.MEMBRANE_HEAT_TO!r}" in s
    assert f"EQ1_RAMP_STEPS = {round(md.MEMBRANE_NPT_RAMP_PS / 0.002)}" in s
    # zero initial velocities (tempi=0)
    assert "setVelocities(" in s
    # the eq1 ramp happens after the barostat is switched on
    assert s.index("MonteCarloMembraneBarostat(") < s.index(
        "ramp(sim, integrator, HEAT_TO, T_FINAL, EQ1_RAMP_STEPS)")


def test_f527_openmm_lipids_held_only_in_mini1_mini2(tmp_path, monkeypatch):
    from molechestra import prmtop as prmtop_io
    from molechestra.export import _index_ranges, export

    _system(tmp_path, md_extra=F520_EXTRA)
    res = _lipid(monkeypatch, tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    ns: dict = {}
    for name in ("RESTRAINED_RANGES", "LIPID_RANGES", "MINI_STAGES"):
        line = next(ln for ln in s.splitlines() if ln.startswith(name + " ="))
        exec(line, ns)                                    # noqa: S102
    pt = tmp_path / "SYS.prmtop"
    labels = prmtop_io.residue_labels(pt)
    ptrs = prmtop_io.residue_pointers(pt) + [prmtop_io.natom(pt) + 1]
    r = labels.index(res)
    lip = list(range(ptrs[r] - 1, ptrs[r + 1] - 1))
    assert ns["LIPID_RANGES"] == _index_ranges(lip)
    held = {i for a, b in ns["RESTRAINED_RANGES"] for i in range(a, b + 1)}
    assert not held & set(lip)
    weights = dict(md.MINI_WEIGHTS)
    assert ns["MINI_STAGES"] == [
        (w, n not in md.MINI_LIPIDS_FREE) for n, w in md.MINI_WEIGHTS]
    assert weights["mini3.in"] in [w for w, h in ns["MINI_STAGES"] if not h]
    # the lipid force is released after the minimisations
    assert s.index("k_lip(0.0)") < s.index("# ---- heating")


def test_f527_openmm_water_keeps_its_heating(tmp_path):
    from molechestra.export import export

    _system(tmp_path, md_extra={"membrane": False, "ntp": 1})
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    assert "ramp_steps = max(HEAT_STEPS // 10, 1)" in s
    assert "LIPID_RANGES = []" in s
    assert "EQ1_RAMP_STEPS = 0" in s


def test_f527_openmm_readme_says_the_10_A_is_applied(tmp_path, monkeypatch):
    """F525: md-inputs applies the 10 A now; the README must not say it does
    not (the F393 text of f491export)."""
    from molechestra.export import export

    _system(tmp_path, md_extra=F520_EXTRA)
    _lipid(monkeypatch, tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    txt = (tmp_path / "openmm" / "README.md").read_text()
    assert "10 A cutoff" in txt
    assert "molechestra's AMBER inputs use 9" not in txt
    assert "skinnb" in txt                   # declared: no OpenMM equivalent
    assert "0 -> 100 K" in txt and "eq1" in txt


# --------------------------------------------------------------------------- #
# GROMACS                                                                      #
# --------------------------------------------------------------------------- #
def _pm(**kw) -> dict:
    p = {"dt_ps": 0.002, "temp": 303.0, "gamma_ln": 2.0,
         "cutoff_nm": md.MEMBRANE_CUT / 10, "min_cutoff_nm": md.DEFAULT_CUT / 10,
         "heat_steps": 2500, "eq_steps": 125000, "prod_steps": 1000,
         "eq_stages": [5.0, 0.0], "ntwx": 100, "membrane": True,
         "barostat": "berendsen", "heat_from": md.MEMBRANE_HEAT_FROM,
         "heat_to": md.MEMBRANE_HEAT_TO, "eq1_ramp_steps": 50000,
         "taup": md.MEMBRANE_TAUP, "amber_ntp3": True}
    p.update(kw)
    return p


def test_f527_gromacs_membrane_mdps(tmp_path):
    from molechestra.export import _mdps

    _mdps(tmp_path, _pm(), [25.0, 15.0, 5.0])
    for n, w in md.MINI_WEIGHTS:
        d = _norm(tmp_path / f"min_{w:g}.mdp")
        assert d["rvdw"] == d["rcoulomb"] == f"{md.DEFAULT_CUT / 10}"
        held = n not in md.MINI_LIPIDS_FREE
        assert (f"-DPOSRES_LIP_{w:g}" in d["define"]) is held, n
    for name in ("heat.mdp", "eq1.mdp", "eq2.mdp", "md.mdp"):
        d = _norm(tmp_path / name)
        assert d["rvdw"] == d["rcoulomb"] == f"{md.MEMBRANE_CUT / 10}", name
        assert "POSRES_LIP" not in d.get("define", ""), name
    heat = _norm(tmp_path / "heat.mdp")
    assert heat["annealing"] == "single"
    assert heat["annealing-time"].split() == ["0", f"{2500 * 0.002:g}"]
    assert heat["annealing-temp"].split() == [
        f"{md.MEMBRANE_HEAT_FROM:g}", f"{md.MEMBRANE_HEAT_TO:g}"]
    assert heat["gen-vel"] == "no"                    # tempi = 0
    eq1 = _norm(tmp_path / "eq1.mdp")
    assert eq1["annealing-time"].split() == ["0", f"{50000 * 0.002:g}"]
    assert eq1["annealing-temp"].split() == [f"{md.MEMBRANE_HEAT_TO:g}",
                                             "303"]
    assert "annealing" not in _norm(tmp_path / "eq2.mdp")
    for name in ("eq1.mdp", "md.mdp"):
        assert _norm(tmp_path / name)["tau-p"] == f"{md.MEMBRANE_TAUP}"


def test_f527_gromacs_water_mdps_unchanged(tmp_path):
    from molechestra.export import _mdps

    p = {"dt_ps": 0.002, "temp": 300.0, "gamma_ln": 2.0, "cutoff_nm": 0.9,
         "heat_steps": 1000, "eq_steps": 1000, "prod_steps": 1000,
         "eq_stages": [5.0, 0.0], "ntwx": 100}
    _mdps(tmp_path, p, [5.0])
    heat = _norm(tmp_path / "heat.mdp")
    assert "annealing" not in heat and heat["gen-vel"] == "yes"
    assert _norm(tmp_path / "min_25.mdp")["define"] == "-DPOSRES_25"
    assert _norm(tmp_path / "md.mdp")["rvdw"] == "0.9"


def test_f531_lipid_atoms_split_per_atom_inside_a_moleculetype():
    """F531 (scientific review of F527): AMBER frees the lipids BY RESIDUE.
    A moleculetype that mixes Lipid21 residues with others (a PIP2 of
    lipid_ext: P2E/P2F head + Lipid21 tails) must hold the head in every
    stage and the tails only in mini1/mini2, not the whole molecule."""
    from molechestra.export import _split_lipid_atoms

    resnames = ["PA", "PA", "P2E", "P2E", "OL"]
    lip, other = _split_lipid_atoms(resnames, {"PA", "OL", "PC"})
    assert lip == [1, 2, 5] and other == [3, 4]          # 1-based, local
    lip, other = _split_lipid_atoms(["ALA", "GLY"], {"PC"})
    assert lip == [] and other == [1, 2]
    lip, other = _split_lipid_atoms(["PC"], set())
    assert lip == [] and other == [1]


def test_f527_gromacs_readme_membrane(tmp_path):
    from molechestra.export import _readme_gromacs

    txt = _readme_gromacs(tmp_path, _pm(lipids=["PC", "PA", "OL"]),
                          [25.0, 15.0, 5.0], 10).read_text()
    assert "molechestra's AMBER inputs use 9" not in txt
    assert "cut=10.0" in txt
    assert "skinnb" in txt and "verlet-buffer-tolerance" in txt
    assert "annealing" in txt
    assert "POSRES_LIP" in txt
    # with taup = 1.0 the README no longer says tau-p differs from AMBER's
    assert "0.2 ps in eq, 5.0 ps in md" not in txt
