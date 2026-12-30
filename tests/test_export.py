"""Tests for 'molechestra export' (D#20): taking the system to OpenMM or GROMACS.

What is protected:
  * that the exported protocol is the one `md-inputs` used (from state.json) and
    not the defaults: if the run was prepared with HMR or another thermostat,
    the export has to respect it;
  * that with HMR the OpenMM script **does not repartition the masses again**:
    they already come repartitioned in the prmtop and doing it twice breaks the
    dynamics;
  * that the GROMACS restraint indices are **local to each moleculetype**. With
    global indices the equilibration would restrain the wrong atoms without
    anything failing;
  * that the equivalences that are APPROXIMATIONS are declared.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from molechestra.errors import PreflightError
from molechestra.export import FORMATS, _label, _insert_includes, _mdp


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


def _system(tmp_path, **md_extra):
    """A small real prmtop/inpcrd (the OpenMM script carries the restrained
    atoms read from the prmtop, F383) + a state.json with what md-inputs
    recorded."""
    fx = Path(__file__).parent / "fixtures"
    (tmp_path / "SYS.prmtop").write_bytes(
        (fx / "restraints_peptide.prmtop").read_bytes())
    (tmp_path / "SYS.inpcrd").write_bytes(
        (fx / "restraints_peptide.inpcrd").read_bytes())
    if md_extra:
        (tmp_path / "state.json").write_text(json.dumps(
            {"version": 1, "stages": {"md-inputs": {"extra": md_extra}}}))
    return tmp_path


# --------------------------------------------------------------------------- #
# Inputs                                                                       #
# --------------------------------------------------------------------------- #
def test_unknown_format_lists_the_available_ones(tmp_path):
    from molechestra.export import export

    with pytest.raises(PreflightError) as e:
        export(_ctx(tmp_path, format="charmm"))
    for f in FORMATS:
        assert f in str(e.value)


def test_without_prmtop_there_is_nothing_to_export(tmp_path):
    from molechestra.export import export

    with pytest.raises(PreflightError, match="prmtop"):
        export(_ctx(tmp_path, format="openmm"))


def test_without_inpcrd_neither(tmp_path):
    from molechestra.export import export

    (tmp_path / "SYS.prmtop").write_text("x")
    with pytest.raises(PreflightError, match="inpcrd"):
        export(_ctx(tmp_path, format="openmm"))


# --------------------------------------------------------------------------- #
# The protocol comes from state.json                                           #
# --------------------------------------------------------------------------- #
def test_protocol_comes_from_what_md_inputs_ran(tmp_path):
    from molechestra.export import _protocol

    _system(tmp_path, temp=310.0, dt_ps=0.004, gamma_ln=1.0, hmr=True,
             prod_ns=100.0, replicas=5, seeds=[1, 2, 3, 4, 5],
             eq_stages=[2.0, 0.0], eq_ps=400.0, heat_ps=50.0, ntwx=5000)
    p = _protocol(_ctx(tmp_path))
    assert p["temp"] == 310.0 and p["dt_ps"] == 0.004
    assert p["gamma_ln"] == 1.0 and p["hmr"] is True
    assert p["replicas"] == 5 and p["seeds"] == [1, 2, 3, 4, 5]
    assert p["prod_steps"] == 25_000_000          # 100 ns / 4 fs
    assert p["eq_steps"] == 50_000                # 400 ps / 2 stages / 4 fs
    assert p["heat_steps"] == 12_500


def test_without_state_json_uses_defaults_and_warns(tmp_path, caplog):
    from molechestra.export import _protocol

    _system(tmp_path)
    with caplog.at_level("WARNING"):
        p = _protocol(_ctx(tmp_path))
    assert p["temp"] == 300.0 and p["dt_ps"] == 0.002
    assert any("defaults" in r.getMessage() for r in caplog.records)


def test_with_chunks_the_ACTUAL_production_is_exported(tmp_path):
    """With --chunk-ns the total can slightly exceed the requested one; the one
    that will actually run is exported."""
    from molechestra.export import _protocol

    _system(tmp_path, prod_ns=7.0, prod_ns_real=7.000002, dt_ps=0.002)
    assert _protocol(_ctx(tmp_path))["prod_ns"] == 7.000002


# --------------------------------------------------------------------------- #
# OpenMM                                                                       #
# --------------------------------------------------------------------------- #
def test_openmm_script_is_valid_python_and_carries_the_protocol(tmp_path):
    from molechestra.export import export

    _system(tmp_path, temp=310.0, dt_ps=0.002, gamma_ln=1.5, prod_ns=20.0,
             seeds=[7, 8], replicas=2, eq_stages=[3.0, 0.0], ntwx=2000)
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    compile(s, "run_md.py", "exec")            # must not break
    assert "TEMP = 310.0 * unit.kelvin" in s
    assert "GAMMA = 1.5 / unit.picosecond" in s
    assert "PROD_STEPS = 10000000" in s
    assert "EQ_WEIGHTS = [3.0, 0.0]" in s
    assert "SEEDS = [7, 8]" in s
    assert "NTWX = 2000" in s


def test_with_HMR_the_script_does_not_repartition_masses_again(tmp_path):
    """The masses are ALREADY repartitioned in the prmtop (tleap --hmr).
    Repartitioning them again in OpenMM would leave the H at ~4.5 amu and the
    dynamics would be different."""
    from molechestra.export import export

    _system(tmp_path, hmr=True, dt_ps=0.004)
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    assert "HMR_IN_PRMTOP = True" in s
    # the guard is in the code, not only in the comment
    assert "if not hmr_already_done and DT >" in s


def test_without_HMR_the_script_still_says_so(tmp_path):
    from molechestra.export import export

    _system(tmp_path, hmr=False)
    export(_ctx(tmp_path, format="openmm"))
    assert "HMR_IN_PRMTOP = False" in \
        (tmp_path / "openmm" / "run_md.py").read_text()


def test_openmm_folder_is_self_contained(tmp_path):
    """prmtop and inpcrd are copied alongside: OpenMM reads them without
    conversion, so the whole folder can be sent to another machine."""
    from molechestra.export import export

    _system(tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    d = tmp_path / "openmm"
    assert (d / "SYS.prmtop").exists() and (d / "SYS.inpcrd").exists()
    assert (d / "run_md.py").exists() and (d / "README.md").exists()


def test_openmm_readme_says_it_is_NOT_identical(tmp_path):
    from molechestra.export import export

    _system(tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    txt = (tmp_path / "openmm" / "README.md").read_text()
    assert "not the **run**" in txt or "not the run" in txt
    assert "integrator" in txt.lower()
    assert "DCD" in txt                       # and how to convert it


def test_thermostat_openmm_lacks_is_warned(tmp_path, caplog):
    from molechestra.export import export

    _system(tmp_path, thermostat="berendsen")
    with caplog.at_level("WARNING"):
        export(_ctx(tmp_path, format="openmm"))
    assert any("Berendsen" in r.getMessage() for r in caplog.records)


def test_destination_can_be_chosen(tmp_path):
    from molechestra.export import export

    _system(tmp_path)
    export(_ctx(tmp_path, format="openmm", export_dir="other/folder"))
    assert (tmp_path / "other" / "folder" / "run_md.py").exists()


# --------------------------------------------------------------------------- #
# GROMACS: pure pieces                                                         #
# --------------------------------------------------------------------------- #
def test_weight_labels_work_as_file_names():
    assert _label(5.0) == "5"
    assert _label(0.5) == "0p5"
    assert _label(25.0) == "25"


def test_mdp_does_not_align_on_comments():
    """If a long comment counted towards the width, every '=' would go to the
    right edge and the file would become unreadable."""
    txt = _mdp({"; un comentario largisimo que no deberia empujar nada": "",
                "dt": "0.002", "integrator": "sd"})
    assert "\ndt         = 0.002" in txt
    assert txt.startswith("; un comentario")
    assert "= \n" not in txt                  # the comment carries no '='


def test_includes_go_inside_their_moleculetype(tmp_path):
    top = tmp_path / "topol.top"
    top.write_text(
        "[ defaults ]\n1 2\n\n"
        "[ moleculetype ]\nPROT 3\n[ atoms ]\n1 X\n\n"
        "[ moleculetype ]\nSOL 3\n[ atoms ]\n1 O\n\n"
        "[ system ]\ntodo\n[ molecules ]\nPROT 1\nSOL 100\n")
    _insert_includes(top, {0: "#ifdef POSRES\n#include \"a.itp\"\n#endif"})
    lines = top.read_text().splitlines()
    i_include = next(i for i, l in enumerate(lines) if "a.itp" in l)
    i_prot = next(i for i, l in enumerate(lines) if l.startswith("PROT 3"))
    i_sol = next(i for i, l in enumerate(lines) if l.startswith("SOL 3"))
    # the include goes AFTER molecule 1 and BEFORE molecule 2
    assert i_prot < i_include < i_sol


def test_without_blocks_topol_is_untouched(tmp_path):
    top = tmp_path / "topol.top"
    original = "[ moleculetype ]\nSOL 3\n[ system ]\nagua\n"
    top.write_text(original)
    _insert_includes(top, {})
    assert top.read_text() == original


def test_last_moleculetype_also_gets_its_block(tmp_path):
    """If the solute were the last molecule before [ system ], the block must
    not get lost because there is no other '[ moleculetype ]' after it."""
    top = tmp_path / "topol.top"
    top.write_text("[ moleculetype ]\nLIG 3\n[ atoms ]\n1 C\n\n"
                   "[ system ]\ntodo\n")
    _insert_includes(top, {0: "#include \"lig.itp\""})
    txt = top.read_text()
    assert "lig.itp" in txt
    assert txt.index("lig.itp") < txt.index("[ system ]")


# --------------------------------------------------------------------------- #
# GROMACS: actual conversion (needs ParmEd)                                    #
# --------------------------------------------------------------------------- #
def test_approximate_equivalences_are_declared(tmp_path):
    from molechestra.export import _readme_gromacs

    p = {"gamma_ln": 2.0, "cutoff_nm": 0.9}
    txt = _readme_gromacs(tmp_path, p, [5.0], 1000).read_text()
    # the three that really matter
    assert "C-rescale" in txt and "approximation" in txt
    assert "DispCorr" in txt and "essential" in txt
    assert "inverse" in txt                   # tau_t = 1/gamma_ln
    assert "0.5" in txt                       # the computed value


def test_mdps_carry_the_dispersion_correction(tmp_path):
    """Without DispCorr the density and the pressure do not match AMBER."""
    from molechestra.export import _mdps

    p = {"dt_ps": 0.002, "temp": 300.0, "gamma_ln": 2.0, "cutoff_nm": 0.9,
         "heat_steps": 50000, "eq_steps": 50000, "prod_steps": 25000000,
         "eq_stages": [5.0, 0.0], "ntwx": 1000}
    written = _mdps(tmp_path, p, [5.0])
    for f in written:
        assert "DispCorr = EnerPres" in f.read_text().replace("  ", " ") or \
            "DispCorr" in f.read_text()
    md = (tmp_path / "md.mdp").read_text()
    assert "integrator" in md and "sd" in md
    assert "tau-t" in md and "0.5" in md      # 1 / gamma_ln
    assert "C-rescale" in md


def test_last_equilibration_stage_has_no_restraints(tmp_path):
    from molechestra.export import _mdps

    p = {"dt_ps": 0.002, "temp": 300.0, "gamma_ln": 2.0, "cutoff_nm": 0.9,
         "heat_steps": 1000, "eq_steps": 1000, "prod_steps": 1000,
         "eq_stages": [5.0, 0.0], "ntwx": 100}
    _mdps(tmp_path, p, [5.0])
    assert "define" in (tmp_path / "eq1.mdp").read_text()
    assert "define" not in (tmp_path / "eq2.mdp").read_text()
    assert "define" not in (tmp_path / "md.mdp").read_text()


@pytest.mark.bash
def test_gromacs_run_is_valid_bash(tmp_path):
    import subprocess

    from molechestra.export import _run_sh

    p = {"eq_stages": [5.0, 2.0, 0.0]}
    sh = _run_sh(tmp_path, p, [5.0, 2.0])
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    txt = sh.read_text()
    assert "gmx grompp" in txt and "gmx mdrun" in txt
    # the equilibration chains the .cpt files so velocities are not regenerated
    assert "-t heat.cpt" in txt


def test_gromacs_without_parmed_says_so(tmp_path, monkeypatch):
    import builtins

    from molechestra.export import export

    _system(tmp_path)
    real = builtins.__import__

    def without_parmed(name, *a, **k):
        if name == "parmed":
            raise ImportError("no parmed")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", without_parmed)
    with pytest.raises(PreflightError, match="ParmEd"):
        export(_ctx(tmp_path, format="gromacs"))


def test_openmm_heating_is_NVT_with_ramp(tmp_path):
    """AMBER's heat.in is ntb=1, ntp=0 and ramps from 100 K to T over the first
    10 %. Heating at NPT and all at once would not be the same protocol."""
    from molechestra.export import export

    _system(tmp_path)
    export(_ctx(tmp_path, format="openmm"))
    s = (tmp_path / "openmm" / "run_md.py").read_text()
    compile(s, "run_md.py", "exec")
    # the barostat is added AFTER heating
    i_heat = s.index("heating: NVT")
    i_baro = s.index("system.addForce(mm.MonteCarloBarostat")
    i_eq = s.index("stepwise equilibration")
    assert i_heat < i_baro < i_eq
    # and there is a temperature ramp
    assert "setTemperature(100.0 * unit.kelvin)" in s
    assert "ramp_steps = max(HEAT_STEPS // 10, 1)" in s
    assert "reinitialize(preserveState=True)" in s
