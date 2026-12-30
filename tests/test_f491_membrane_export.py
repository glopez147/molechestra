"""F491: a bilayer exported to OpenMM/GROMACS came out with an ISOTROPIC
barostat.

In AMBER a membrane system runs with ntp=3, csurften=3, gamma_ten=0.0 (x-y
coupled, z free, zero tension; F483). The export always wrote
`mm.MonteCarloBarostat` (isotropic) and `pcoupltype = isotropic`: the box
scaled equally along the three axes, which for a bilayer is another system.

What is protected:
  * a membrane system is detected from state.json (md-inputs `membrane`/`ntp`,
    or the tleap record / meta of the membrane), with the lipid residues of
    the prmtop (`membrane.lipid_residues()`) as the fallback when state.json
    says nothing;
  * OpenMM gets `MonteCarloMembraneBarostat` with XYIsotropic + ZFree and zero
    surface tension; GROMACS gets `pcoupltype = semiisotropic`;
  * the approximations (AMBER uses Berendsen, OpenMM only has Monte Carlo
    barostats) are declared in the README;
  * a soluble system keeps the isotropic barostat.
"""

from __future__ import annotations

import json
from pathlib import Path

#: F530: a membrane md-inputs record carries the F520 keys (an older one
#: makes the export abort)
MEMBRANE_MD = {"membrane": True, "ntp": 3, "barostat": "berendsen",
               "cut": 10.0, "heat_ps": 5.0, "heat_from_K": 0.0,
               "heat_to_K": 100.0, "eq1_ramp_ps": 100.0}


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


def _system(tmp_path, md_extra=None, tleap_extra=None, meta=None):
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
    data = {"version": 1, "stages": stages}
    if meta is not None:
        data["meta"] = meta
    (tmp_path / "state.json").write_text(json.dumps(data))
    return tmp_path


def _p(membrane: bool) -> dict:
    return {"dt_ps": 0.002, "temp": 300.0, "gamma_ln": 2.0, "cutoff_nm": 0.9,
            "heat_steps": 1000, "eq_steps": 1000, "prod_steps": 1000,
            "eq_stages": [5.0, 0.0], "ntwx": 100, "membrane": membrane,
            "barostat": "berendsen" if membrane else "mc",
            # F527: what _protocol gives a bilayer (F521 heating)
            "heat_from": 0.0 if membrane else 100.0,
            "heat_to": 100.0 if membrane else 300.0,
            "eq1_ramp_steps": 500 if membrane else 0}


# --------------------------------------------------------------------------- #
# Detection                                                                    #
# --------------------------------------------------------------------------- #
def test_f491_membrane_detected_from_md_inputs(tmp_path):
    from molechestra.export import _membrane_system

    _system(tmp_path, md_extra=MEMBRANE_MD)
    assert _membrane_system(_ctx(tmp_path), tmp_path / "SYS.prmtop") is True


def test_f491_membrane_detected_from_tleap_without_md_inputs(tmp_path):
    from molechestra.export import _membrane_system

    _system(tmp_path, tleap_extra={"membrane": True, "lipids": "POPC"})
    assert _membrane_system(_ctx(tmp_path), tmp_path / "SYS.prmtop") is True


def test_f491_soluble_system_is_not_a_membrane(tmp_path):
    from molechestra.export import _membrane_system

    _system(tmp_path, md_extra={"membrane": False, "ntp": 1})
    assert _membrane_system(_ctx(tmp_path), tmp_path / "SYS.prmtop") is False


def test_f491_without_state_the_lipid_residues_of_the_prmtop_decide(
        tmp_path, monkeypatch, caplog):
    """No md-inputs/tleap record (e.g. --prmtop of another folder): the
    lipid residues of the prmtop decide, with the SAME set the membrane module
    uses. The fixture is a peptide; one of its residues is declared a lipid so
    the fallback is exercised on a real prmtop."""
    from molechestra import membrane, prmtop as prmtop_io
    from molechestra.export import _membrane_system

    _system(tmp_path)
    pt = tmp_path / "SYS.prmtop"
    assert _membrane_system(_ctx(tmp_path), pt) is False
    some_residue = prmtop_io.residue_labels(pt)[1]
    monkeypatch.setattr(membrane, "lipid_residues",
                        lambda lib=None: frozenset({some_residue}))
    with caplog.at_level("WARNING"):
        assert _membrane_system(_ctx(tmp_path), pt) is True
    assert any(some_residue in r.getMessage() for r in caplog.records)


def test_f491_md_inputs_isotropic_on_a_bilayer_is_warned(tmp_path, caplog):
    """tleap built a bilayer but md-inputs recorded ntp=1: the AMBER run was
    isotropic. The export still uses the membrane barostat and says so."""
    from molechestra.export import _membrane_system

    _system(tmp_path, md_extra={"membrane": False, "ntp": 1},
            tleap_extra={"membrane": True})
    with caplog.at_level("WARNING"):
        assert _membrane_system(_ctx(tmp_path), tmp_path / "SYS.prmtop")
    assert any("ntp=1" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# OpenMM                                                                       #
# --------------------------------------------------------------------------- #
def test_f491_openmm_membrane_gets_the_membrane_barostat(tmp_path):
    from molechestra.export import export

    _system(tmp_path, md_extra=MEMBRANE_MD)
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    compile(s, "run_md.py", "exec")
    assert "mm.MonteCarloBarostat(" not in s
    assert "mm.MonteCarloMembraneBarostat(" in s
    assert "MonteCarloMembraneBarostat.XYIsotropic" in s
    assert "MonteCarloMembraneBarostat.ZFree" in s
    assert "0.0 * unit.bar * unit.nanometer" in s       # zero tension
    # still after heating (heat.in is NVT)
    assert s.index("heating: NVT") < s.index(
        "system.addForce(mm.MonteCarloMembraneBarostat") < s.index(
        "stepwise equilibration")


def test_f491_openmm_membrane_readme_declares_the_approximation(tmp_path):
    from molechestra.export import export

    _system(tmp_path, md_extra=MEMBRANE_MD)
    export(_ctx(tmp_path, format="openmm"))
    txt = (tmp_path / "openmm" / "README.md").read_text()
    assert "semi-isotropic" in txt
    assert "Berendsen" in txt and "approximation" in txt
    assert "3.78" in txt                       # the Lipid21 measurement
    assert "10.1021/acs.jctc.1c01217" in txt


def test_f491_openmm_soluble_keeps_isotropic(tmp_path):
    from molechestra.export import export

    _system(tmp_path, md_extra={"membrane": False, "ntp": 1})
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    assert "mm.MonteCarloBarostat(PRESSURE, TEMP, MCBARINT)" in s
    assert "MonteCarloMembraneBarostat" not in s


# --------------------------------------------------------------------------- #
# GROMACS                                                                      #
# --------------------------------------------------------------------------- #
def _norm(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if ln.startswith(";") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def test_f491_gromacs_membrane_is_semiisotropic(tmp_path):
    from molechestra.export import _mdps

    _mdps(tmp_path, _p(True), [5.0])
    for name in ("eq1.mdp", "eq2.mdp", "md.mdp"):
        d = _norm(tmp_path / name)
        assert d["pcoupl"] == "C-rescale", name
        assert d["pcoupltype"] == "semiisotropic", name
        # semiisotropic asks for two values: x/y and z
        assert d["ref-p"].split() == ["1.0", "1.0"], name
        assert len(d["compressibility"].split()) == 2, name
    assert _norm(tmp_path / "heat.mdp")["pcoupl"] == "no"


def test_f491_gromacs_soluble_stays_isotropic(tmp_path):
    from molechestra.export import _mdps

    _mdps(tmp_path, _p(False), [5.0])
    d = _norm(tmp_path / "md.mdp")
    assert d["pcoupltype"] == "isotropic"
    assert d["ref-p"] == "1.0"


def test_f491_gromacs_membrane_readme_declares_it(tmp_path):
    from molechestra.export import _readme_gromacs

    txt = _readme_gromacs(tmp_path, _p(True), [5.0], 1000).read_text()
    assert "semiisotropic" in txt
    assert "ntp=3" in txt and "csurften=3" in txt
    assert "Berendsen" in txt and "approximation" in txt


# --------------------------------------------------------------------------- #
# F513: grompp refuses NPT + absolute position restraints without -maxwarn     #
# --------------------------------------------------------------------------- #
def test_f513_restrained_npt_mdp_sets_refcoord_scaling(tmp_path):
    """Measured with gmx grompp 2026.3 on an exported system: 'You are using
    pressure coupling with absolute position restraints, this will give
    artifacts. Use the refcoord_scaling option.' is a WARNING, and
    run_gromacs.sh runs grompp without -maxwarn: eq1 never started."""
    from molechestra.export import _mdps

    for membrane in (False, True):
        d = tmp_path / str(membrane)
        d.mkdir()
        _mdps(d, _p(membrane), [5.0])
        eq1 = _norm(d / "eq1.mdp")
        assert eq1["define"].startswith("-DPOSRES")
        assert eq1["refcoord-scaling"] == "all"
        # without restraints there is nothing to scale
        assert "refcoord-scaling" not in _norm(d / "eq2.mdp")
        assert "refcoord-scaling" not in _norm(d / "md.mdp")


# --------------------------------------------------------------------------- #
# Scientific review: the README says WHICH AMBER protocol it is compared with  #
# --------------------------------------------------------------------------- #
def test_f491_without_md_inputs_readme_does_not_claim_an_amber_run(tmp_path):
    """Only tleap recorded the bilayer: AMBER ran nothing, and the protocol
    md-inputs would write uses Berendsen, not the general 'mc' default."""
    from molechestra.export import export

    _system(tmp_path, tleap_extra={"membrane": True})
    export(_ctx(tmp_path, format="openmm"))
    txt = (tmp_path / "openmm" / "README.md").read_text()
    assert "md-inputs has not been run" in txt
    assert "AMBER ran this bilayer" not in txt
    assert "AMBER runs it" not in txt


def test_f491_isotropic_md_inputs_on_bilayer_is_said_in_the_readme(tmp_path):
    from molechestra.export import _readme_gromacs

    p = dict(_p(True), amber_ntp3=False, barostat="mc")
    txt = _readme_gromacs(tmp_path, p, [5.0], 10).read_text()
    assert "`ntp=1`" in txt and "not** what a bilayer needs" in txt


def test_f491_readme_declares_tau_p_against_amber_taup(tmp_path):
    from molechestra.export import _readme_gromacs

    txt = _readme_gromacs(tmp_path, dict(_p(True), amber_ntp3=True),
                          [5.0], 10).read_text()
    assert "tau-p = 1.0" in txt and "taup" in txt
    assert "refcoord-scaling = all" in txt


def test_f491_state_says_soluble_but_prmtop_is_a_bilayer(tmp_path,
                                                         monkeypatch, caplog):
    """--prmtop of a bilayer with a state.json that recorded a soluble
    md-inputs: the lipid residues still decide, with a warning."""
    from molechestra import membrane, prmtop as prmtop_io
    from molechestra.export import _membrane_system

    _system(tmp_path, md_extra={"membrane": False, "ntp": 1})
    pt = tmp_path / "SYS.prmtop"
    res = prmtop_io.residue_labels(pt)[1]
    monkeypatch.setattr(membrane, "lipid_residues",
                        lambda lib=None: frozenset({res}))
    with caplog.at_level("WARNING"):
        assert _membrane_system(_ctx(tmp_path), pt) is True
    assert any(res in r.getMessage() for r in caplog.records)
