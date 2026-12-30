"""F445: `--mcpb-fc empirical` only exists for zinc, and molechestra found out AFTER
spending the whole QM.

MCPB.py's empirical mode (`-s 2e`) fits the metal-ligand force constants from
tables that only exist for Zn-N, Zn-O and Zn-S
(`pymsmt/mcpb/gene_final_frcmod_file.py`, `fcfit_ep_bond`): with any other
metal it raises

    pymsmtError: Error: Not support metal ion other than Znic in current
    version, more metal ions will be supported in future version.

That step runs AFTER the QM, so on 2026-11-27 an Fe run burned ~53 min of SCF
and ESP per state before dying, with a message that does not name the flag that
caused it. The guard has to fire before anything is computed.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from molechestra import mcpb
from molechestra.errors import PreflightError

ION_MOL2 = """@<TRIPOS>MOLECULE
{el}
    1     0     1     0     0
SMALL
User Assigned Charge


@<TRIPOS>ATOM
      1 {el:<4s}        0.0000    0.0000    0.0000 {el:<4s}     1 {el:<4s}      2.000000
@<TRIPOS>BOND
@<TRIPOS>SUBSTRUCTURE
     1 {el:<4s}        1 TEMP              0 ****  ****    0 ROOT
"""

SITE_IN = """original_pdb SITE.pdb
group_name SITE
cut_off 2.8
ion_ids 26
ion_mol2files {ion}
naa_mol2files HEM.mol2
frcmod_files HEM.frcmod
gaff 2
force_field ff14SB
water_model TIP3P
software_version g16
large_opt 0
"""


def _site(tmp_path, element):
    ion = f"{element}.mol2"
    (tmp_path / ion).write_text(ION_MOL2.format(el=element), encoding="utf-8")
    inp = tmp_path / "SITE.in"
    inp.write_text(SITE_IN.format(ion=ion), encoding="utf-8")
    return inp


def _args(fc):
    return SimpleNamespace(mcpb_fc=fc, mcpb_water_angle=None,
                           mcpb_no_opt=True)


def test_empirical_with_iron_stops_before_the_qm(tmp_path):
    inp = _site(tmp_path, "FE")
    with pytest.raises(PreflightError) as e:
        mcpb.check_empirical_metal(inp, _args("empirical"))
    said = str(e.value)
    assert "--mcpb-fc" in said, said          # names the flag that caused it
    assert "FE" in said.upper(), said         # names the metal
    assert "zn" in said.lower(), said         # says what it DOES support


def test_empirical_with_zinc_is_fine(tmp_path):
    inp = _site(tmp_path, "ZN")
    mcpb.check_empirical_metal(inp, _args("empirical"))


@pytest.mark.parametrize("element", ["FE", "CU", "NI", "MG"])
def test_the_default_seminario_mode_accepts_any_metal(tmp_path, element):
    """The guard is about the EMPIRICAL mode only: Seminario comes from the
    Hessian and works for any metal, which is what the rest of the project
    runs."""
    inp = _site(tmp_path, element)
    mcpb.check_empirical_metal(inp, _args(None))


def test_an_unreadable_ion_file_does_not_invent_an_answer(tmp_path):
    """If the element cannot be read, the guard must not silently let a run
    through that is going to die an hour later -nor abort a legitimate one on a
    guess. It says so."""
    inp = _site(tmp_path, "FE")
    (tmp_path / "FE.mol2").write_text("not a mol2\n", encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        mcpb.check_empirical_metal(inp, _args("empirical"))
    assert "FE.mol2" in str(e.value)


def test_the_guard_runs_in_the_command_before_the_qm(tmp_path, monkeypatch):
    """It is not enough for the guard to exist: `molechestra mcpb` has to call it,
    and BEFORE run_qm."""
    inp = _site(tmp_path, "FE")
    called = []
    monkeypatch.setattr(mcpb, "run_qm",
                        lambda *a, **k: called.append("run_qm"))
    ctx = SimpleNamespace(args=SimpleNamespace(
        mcpb_input=str(inp), mcpb_steps="qm,2,3", mcpb_fc="empirical",
        mcpb_water_angle=None, mcpb_no_opt=True))
    with pytest.raises(PreflightError):
        mcpb.mcpb_cmd(ctx)
    assert not called, "the QM was launched before the guard fired"


def test_asking_only_for_the_charges_is_allowed_with_any_metal(tmp_path,
                                                               monkeypatch):
    """`--mcpb-steps qm,3` skips the step that only knows zinc, so it must NOT
    abort: it is the way to rescue a run whose ESP is already on disk."""
    inp = _site(tmp_path, "FE")
    called = []
    monkeypatch.setattr(mcpb, "run_qm",
                        lambda *a, **k: called.append("run_qm"))
    ctx = SimpleNamespace(args=SimpleNamespace(
        mcpb_input=str(inp), mcpb_steps="qm,3", mcpb_fc="empirical",
        mcpb_water_angle=None, mcpb_no_opt=True))
    mcpb.mcpb_cmd(ctx)
    assert called == ["run_qm"]
