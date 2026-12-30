"""F510-F512 / F520-F529: the membrane protocol that the first asymmetric e2e
could not equilibrate (the GPU station, RTX 5080; 1AFO in
POPC:CHL1//POPC:POPE:POPS, 2026-12-06).

Sources (the literature folder of the review, quoted in ANALISIS F520):
  * Amber tutorial 38 (packmol-memgen + Lipid21), equi_inputs:
    06_nvt_initial.in (5 ps NVT 0->100 K, restraintmask=':PROTEIN',
    skinnb=5), 07_npt_initial.in (NPT, restraintmask=':PROTEIN', 100->300 K
    over 50000 steps x 0.002 ps = 100 ps, taup default, skinnb=5).
  * Amber 26 manual: taup "The recommended value is between 1.0 and 5.0 ps.
    Default value is 1.0".
  * packmol-memgen of AmberTools 26 (main.py): the lipids are counted on
    X_len*Y_len without lip_offset; with --pbc the 'inside box' lines are
    dropped and a 'pbc' line is written (verified on 2026-12-06 with
    --notrun in the WSL ambertools26 env).
  * Park et al. 2015, doi 10.1021/acs.jctc.5b00232 (<= 5 % mismatch);
    Doktorova & Weinstein 2018, doi 10.1016/j.bpj.2018.09.008.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from molechestra import membrane
from molechestra import s11_mdinputs as mdi
from molechestra.errors import PreflightError


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _run(tmp_path: Path, **extra) -> Path:
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s11_mdinputs import md_inputs
    from molechestra.state import State

    args = argparse.Namespace(
        output=str(tmp_path), prod_ns=1, replicas=1, ntpr=None, ntwr=None,
        ntwx=None, ntwe=None, engine="sander", seeds=None, no_clean=False,
        system_name="T", resname="LIG", **extra)
    md_inputs(Ctx(args=args, paths=Paths(tmp_path), state=State(tmp_path),
                  work=tmp_path))
    return tmp_path


def _mask(text: str) -> str | None:
    m = re.search(r"restraintmask='([^']*)'", text)
    return m.group(1) if m else None


def _read(d: Path, name: str) -> str:
    return (d / name).read_text(encoding="utf-8")


def _atom(resname, resseq, *, name="C1", elem="C", z=0.0, x=0.0, serial=1,
          chain="A"):
    return ("ATOM  " + f"{serial:>5}" + " " + f"{name:<4}"[:4] + " "
            + f"{resname:<4}"[:4] + chain + f"{resseq:>4}" + " " + "   "
            + f"{x:8.3f}{0.0:8.3f}{z:8.3f}" + f"{1.0:6.2f}{0.0:6.2f}"
            + " " * 10 + f"{elem:>2}")


# --------------------------------------------------------------------------- #
# F511: what is held during the equilibration of a membrane                    #
# --------------------------------------------------------------------------- #
def test_f511_membrane_eq_mask_leaves_the_lipids_free(tmp_path):
    d = _run(tmp_path, membrane="POPC")
    lipids = membrane.lipid_residues()
    for name in ("mini3.in", "heat.in", "eq1.in", "eq2.in", "eq3.in",
                 "eq4.in"):
        mask = _mask(_read(d, name))
        assert mask is not None, name
        assert mask.startswith("!:WAT,Na+,Cl-,"), (name, mask)
        freed = set(mask.split("!:", 1)[1].split("|")[0].split(","))
        assert lipids <= freed, (name, mask)
        assert len(mask) <= mdi.MAX_RESTRAINTMASK


def test_f511_membrane_first_minimisations_still_hold_the_lipids(tmp_path):
    """Tutorial 38: 01/02 minimise the water with :PROTEIN+LIPID held; the
    membrane moves from 03 on (protein + ligand held)."""
    d = _run(tmp_path, membrane="POPC")
    for name in ("mini1.in", "mini2.in"):
        assert _mask(_read(d, name)) == "!:WAT,Na+,Cl-", name


def test_f511_water_system_mask_is_the_historical_one(tmp_path):
    d = _run(tmp_path)
    for name in ("mini1.in", "mini2.in", "mini3.in", "heat.in", "eq1.in"):
        assert _mask(_read(d, name)) == "!:WAT,Na+,Cl-", name


def test_f511_mask_lists_only_the_lipids_of_this_prmtop(tmp_path,
                                                        monkeypatch):
    from molechestra import prmtop as prmtop_io
    (tmp_path / "SYS.prmtop").write_text("x", encoding="utf-8")
    monkeypatch.setattr(mdi, "_prmtop_path", lambda ctx: tmp_path / "SYS.prmtop")
    monkeypatch.setattr(prmtop_io, "residue_labels",
                        lambda p: ["MET", "ALA", "PA", "PC", "OL", "CHL",
                                   "WAT", "Na+", "Cl-"])
    assert mdi.membrane_lipids(object()) == ["CHL", "OL", "PA", "PC"]


def test_f511_a_solute_named_like_a_lipid_aborts(tmp_path):
    """A ligand called PC would be freed with the lipids without a word."""
    cpx = tmp_path / "complex.pdb"
    cpx.write_text(_atom("ALA", 1) + "\n" + _atom("PC", 2, serial=2)
                   + "\nEND\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="PC"):
        mdi.check_lipid_names_against_solute(cpx, ["PA", "PC", "OL"])


def test_f511_the_state_records_the_two_masks(tmp_path):
    import json
    d = _run(tmp_path, membrane="POPC")
    extra = json.loads((d / "state.json").read_text())["stages"][
        "md-inputs"]["extra"]
    assert extra["restraintmask"] != extra["restraintmask_lipids_held"]
    assert extra["restraintmask_lipids_held"] == "!:WAT,Na+,Cl-"


# --------------------------------------------------------------------------- #
# F521: taup, skinnb and the heating of a membrane                             #
# --------------------------------------------------------------------------- #
def test_f521_membrane_taup_is_one_ps_in_eq_and_production(tmp_path):
    d = _run(tmp_path, membrane="POPC")
    for name in ("eq1.in", "eq5.in", "md.in"):
        txt = _read(d, name)
        assert "barostat=1, taup=1.0," in txt, name
        assert "csurften=3, gamma_ten=0.0, ninterface=2," in txt, name


def test_f521_water_berendsen_taup_is_unchanged(tmp_path):
    d = _run(tmp_path, barostat="berendsen")
    assert "taup=0.2," in _read(d, "eq1.in")
    assert "taup=5.0," in _read(d, "md.in")


def test_f521_membrane_md_stages_carry_skinnb_5(tmp_path):
    d = _run(tmp_path, membrane="POPC")
    for name in ("heat.in", "eq1.in", "eq5.in", "md.in"):
        txt = _read(d, name)
        assert re.search(r"&ewald\s+skinnb=5\.0,", txt) or \
            "skinnb=5.0," in txt, name


def test_f521_water_system_has_no_new_ewald(tmp_path):
    d = _run(tmp_path)
    assert "&ewald" not in _read(d, "heat.in")
    assert "&ewald" not in _read(d, "eq1.in")
    assert "skinnb=1.0," in _read(d, "md.in")


def test_f521_membrane_heat_is_5_ps_nvt_to_100_k(tmp_path):
    d = _run(tmp_path, membrane="POPC")
    txt = _read(d, "heat.in")
    assert "nstlim=2500," in txt                      # 5 ps / 0.002
    assert "ntb=1, ntp=0," in txt                     # NVT
    assert "tempi=0.0," in txt
    assert "value1=0.0, value2=100.0" in txt


def test_f521_membrane_eq1_ramps_100_to_t_over_100_ps(tmp_path):
    d = _run(tmp_path, membrane="POPC")
    eq1 = _read(d, "eq1.in")
    assert "nmropt=1," in eq1
    assert ("&wt type='TEMP0', istep1=0, istep2=50000, value1=100.0, "
            "value2=300.0, &end") in eq1
    assert "&wt type='END' &end" in eq1
    assert "nmropt=0," in _read(d, "eq2.in")


def test_f521_water_heat_and_eq_are_unchanged(tmp_path):
    d = _run(tmp_path)
    heat = _read(d, "heat.in")
    assert "nstlim=50000," in heat and "tempi=100.0," in heat
    assert "value1=100.0, value2=300.0" in heat
    eq1 = _read(d, "eq1.in")
    assert "nmropt=0," in eq1 and "&wt" not in eq1


def test_f521_membrane_heat_ps_from_the_console_wins(tmp_path):
    d = _run(tmp_path, membrane="POPC", heat_ps=10.0)
    assert "nstlim=5000," in _read(d, "heat.in")


def test_f521_short_eq1_ramps_over_the_whole_stage(tmp_path):
    d = _run(tmp_path, membrane="POPC", eq_ps=50.0)    # 5 x 10 ps
    assert "istep2=5000, value1=100.0, value2=300.0" in _read(d, "eq1.in")


def test_f521_user_restraints_still_go_after_the_ramp(tmp_path):
    from molechestra import restraints
    d = _run(tmp_path, membrane="POPC")
    txt = restraints.inject(_read(d, "eq1.in"))
    assert txt.count("&wt type='END'") == 1
    end = txt.index("&wt type='END'")
    assert txt.index("DISANG=") > end
    assert txt.index("type='TEMP0'") < end


# --------------------------------------------------------------------------- #
# F510 / F512: the packing advice and --membrane-pbc                           #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("used", [None, 1.1, 1.2, 1.8])
def test_f510_advice_always_says_lip_offset_dilutes(used):
    text = membrane.lip_offset_advice(used)
    assert "dilut" in text.lower()
    assert "**--membrane-lip-offset" not in text
    assert "--membrane-nloop" in text
    assert "--membrane-pbc" in text
    if used is not None:
        assert f"{used:g}" in text


def test_f512_advice_does_not_generalise_nloop():
    text = membrane.lip_offset_advice(None)
    assert "NOT enough" not in text
    assert "F512" in text and "F234" in text


def test_f512_advice_with_pbc_already_used():
    text = membrane.lip_offset_advice(None, pbc=True, nloop=200)
    assert "already" in text.lower() and "200" in text


def test_f510_lip_offset_help_no_longer_calls_it_the_measured_lever():
    from molechestra.cli import build_parser
    helps = {a.dest: a.help for a in build_parser()._actions
             if getattr(a, "help", None)}
    h = helps.get("membrane_lip_offset")
    if h is None:           # the option lives in a subparser
        h = _subparser_help("membrane_lip_offset")
    assert "MEASURED lever" not in h
    assert "dilut" in h.lower()


def _subparser_help(dest):
    from molechestra.cli import build_parser
    p = build_parser()
    for act in p._actions:
        if isinstance(act, argparse._SubParsersAction):
            for sub in act.choices.values():
                for a in sub._actions:
                    if a.dest == dest:
                        return a.help
    raise AssertionError(dest)


def test_f522_nloop_help_does_not_claim_packmol_default_50():
    h = _subparser_help("membrane_nloop")
    assert "default 50" not in h


def test_f523_pbc_goes_to_packmol_memgen(tmp_path):
    comp = membrane.parse_composition("POPC", None)
    cmd = membrane.command(comp, pdb=Path("c.pdb"), output_pdb=Path("o.pdb"),
                           pbc=True)
    assert "--pbc" in cmd
    cmd = membrane.command(comp, pdb=Path("c.pdb"), output_pdb=Path("o.pdb"))
    assert "--pbc" not in cmd


def test_f523_box_is_read_from_the_pbc_line(tmp_path):
    """With --pbc packmol-memgen writes NO 'inside box' at all (verified
    with --notrun, AmberTools 26): the cell is the 'pbc' line."""
    inp = tmp_path / "packmol.inp"
    inp.write_text(
        "tolerance 2.0\nnloop 100\n\n"
        "pbc -20.00 -20.00 -40.50 20.00 20.00 40.50 \n\n"
        "structure POPC.pdb\n  nloop 20\n  number 24\n"
        "  atoms 47 66\n    below plane 0. 0. 1. -18.0\n  end atoms\n"
        "end structure\n", encoding="utf-8")
    assert membrane.packmol_box(inp) == (40.0, 40.0, 81.0)


def test_f523_pbc_with_lip_offset_aborts():
    a = argparse.Namespace(membrane="POPC", membrane_pbc=True,
                           membrane_lip_offset=1.2, water=None,
                           box_shape=None, buffer=None)
    with pytest.raises(PreflightError, match="lip-offset"):
        membrane.check_options(a)


def test_f523_pbc_is_a_membrane_option_and_a_tleap_arg():
    from molechestra.state import MEMBRANE_OPTIONS, STAGE_ARGS
    assert "membrane_pbc" in MEMBRANE_OPTIONS
    assert "membrane_pbc" in STAGE_ARGS["tleap"]


# --------------------------------------------------------------------------- #
# F524: area per molecule of each leaflet                                      #
# --------------------------------------------------------------------------- #
PARM = """#WARNING!!!!! This values are not necessarily accurate
#NAME      Polar_atoms Tail_atoms        APL_FF     APL_EXP          V       Charge  Head_Boundary Tail_Boundary     CH3:CH2:CH     VH   CHARMM Full-name
CHL1        1,2         67,71             19          39           640        0           18          4                  X          X        Y  cholesterol
POPC        47,66        131,43            67          64          XXXX        0           18          4               2:28:2       319       Y  1-palmitoyl
POPE        47,57        122,43            55          57          XXXX        0           18          4               2:28:2       253       Y  1-palmitoyl
XXXL        1,2         3,4               XX          50          XXXX        0           18          4               2:28:2       253       Y  nothing
"""


def test_f524_apl_ff_column_is_read(tmp_path):
    p = tmp_path / "memgen.parm"
    p.write_text(PARM, encoding="utf-8")
    apl = membrane.tabulated_apl(p)
    assert apl == {"CHL1": 19.0, "POPC": 67.0, "POPE": 55.0}


def _two_leaflets(tmp_path):
    lines, s, r = [], 1, 1
    # upper: 3 POPC + 1 CHL ; lower: 2 POPC
    for x, z in ((0, 20.0), (8, 20.0), (16, 20.0), (-8, -20.0), (4, -20.0)):
        lines.append(_atom("PC", r, name="P31", elem="P", z=z, x=x,
                           serial=s))
        lines.append(_atom("PA", r, name="C12", z=z - 8 if z > 0 else z + 8,
                           x=x, serial=s + 1))
        s, r = s + 2, r + 1
    lines.append(_atom("CHL", r, name="O1", elem="O", z=15.0, serial=s))
    lines.append(_atom("CHL", r, name="C1", z=8.0, serial=s + 1))
    p = tmp_path / "bilayer.pdb"
    p.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    return p


def test_f524_leaflet_areas_are_box_area_over_molecules(tmp_path):
    rep = membrane.leaflet_areas(_two_leaflets(tmp_path), (40.0, 40.0))
    assert rep["upper"]["molecules"] == 4
    assert rep["lower"]["molecules"] == 2
    assert rep["upper"]["area_per_molecule"] == pytest.approx(400.0)
    assert rep["lower"]["area_per_molecule"] == pytest.approx(800.0)


def test_f524_tabulated_mismatch_uses_the_composition_of_each_leaflet(
        tmp_path):
    p = tmp_path / "memgen.parm"
    p.write_text(PARM, encoding="utf-8")
    # packmol-memgen: the FIRST '//' leaflet is the LOWER one
    comp = membrane.parse_composition("POPC//POPC:CHL1", "1//3:1")
    rep = membrane.leaflet_areas(_two_leaflets(tmp_path), (40.0, 40.0),
                                 comp=comp, parm=p)
    up = 4 * (3 * 67 + 19) / 4          # 4 molecules x weighted APL
    low = 2 * 67
    assert rep["upper"]["tabulated_area"] == pytest.approx(up)
    assert rep["lower"]["tabulated_area"] == pytest.approx(low)
    assert rep["tabulated_mismatch"] == pytest.approx(abs(up - low) / up,
                                                  abs=1e-4)


def test_f524_asymmetric_report_warns_with_the_sources(tmp_path, caplog):
    p = tmp_path / "memgen.parm"
    p.write_text(PARM, encoding="utf-8")
    comp = membrane.parse_composition("POPC//POPC:CHL1", "1//3:1")
    rep = membrane.leaflet_areas(_two_leaflets(tmp_path), (40.0, 40.0),
                                 comp=comp, parm=p)
    with caplog.at_level("WARNING"):
        membrane.log_leaflet_areas(rep, comp, where="tleap")
    assert "10.1016/j.bpj.2018.09.008" in caplog.text
    assert "10.1021/acs.jctc.5b00232" in caplog.text
    assert "upper" in caplog.text.lower() and "lower" in caplog.text.lower()


def test_f524_without_the_parm_there_is_no_made_up_mismatch(tmp_path):
    comp = membrane.parse_composition("POPC//POPC:CHL1", "1//3:1")
    rep = membrane.leaflet_areas(_two_leaflets(tmp_path), (40.0, 40.0),
                                 comp=comp, parm=tmp_path / "missing.parm")
    assert rep["tabulated_mismatch"] is None


# --------------------------------------------------------------------------- #
# F525: the 10 A cutoff of Lipid21                                             #
# --------------------------------------------------------------------------- #
def test_f525_membrane_md_stages_use_the_10_a_cutoff(tmp_path):
    """Lipid21 (doi 10.1021/acs.jctc.1c01217): "PME was used to treat all
    electrostatic interactions with a real space cutoff of 10 A"; its
    official prod.in: cut=10.0. Measured in the e2e: eq1.in/md.in had 9.0."""
    d = _run(tmp_path, membrane="POPC")
    for name in ("heat.in", "eq1.in", "eq5.in", "md.in"):
        assert "cut=10.0," in _read(d, name), name
    # minimisation: tutorial 38 does not set cut there; molechestra keeps its own
    assert "cut=9.0," in _read(d, "mini1.in")


def test_f525_water_system_keeps_9_a(tmp_path):
    d = _run(tmp_path)
    for name in ("heat.in", "eq1.in", "md.in", "mini1.in"):
        assert "cut=9.0," in _read(d, name), name


def test_f525_membrane_gamd_uses_10_a(tmp_path):
    d = _run(tmp_path, membrane="POPC", gamd=True)
    assert "cut=10.0," in _read(d, "gamd.in")


def test_f524_validate_reports_the_leaflets_and_never_fails(tmp_path,
                                                           monkeypatch):
    from types import SimpleNamespace

    from molechestra import s10_validate
    pdb = _two_leaflets(tmp_path)
    monkeypatch.setattr(membrane, "prmtop_box", lambda p: (40.0, 40.0, 90.0))
    s = SimpleNamespace(
        extra_tleap={"membrane": True, "lipids": "POPC//POPC:CHL1",
                     "lipid_ratio": "1//3:1", "lipid_amount_flag": "--ratio"},
        prmtop=tmp_path / "SYS.prmtop", p=SimpleNamespace(solv_pdb=pdb),
        report={})
    assert s10_validate._check_leaflets(s) == []
    assert s.report["leaflets"]["upper"]["molecules"] == 4
    assert s10_validate._check_leaflets(
        SimpleNamespace(extra_tleap={}, report={})) == []


# --------------------------------------------------------------------------- #
# methods: the membrane protocol as it ran                                     #
# --------------------------------------------------------------------------- #
def test_f521_methods_describes_the_membrane_protocol(tmp_path):
    import json

    from molechestra.methods import Data, _text
    d = _run(tmp_path, membrane="POPC")
    state = json.loads((d / "state.json").read_text())
    en = " ".join(_text(Data(d, state, "en"), "en")[0])
    es = " ".join(_text(Data(d, state, "es"), "es")[0])
    assert "from 0 to 100 K over 5 ps" in en
    assert "from 100 to 300 K during the first 100 ps" in en
    assert "not on the lipids" in en
    assert "pressure relaxation time of 1 ps" in en
    assert "csurften=3" in en
    assert "10 A cutoff" in en
    assert "de 0 a 100 K en 5 ps" in es and "no sobre los lipidos" in es


def test_f526_methods_does_not_call_the_first_leaflet_outer(tmp_path):
    from molechestra.methods import Data, _text
    state = {"version": 1, "stages": {"tleap": {"status": "done", "args": {},
             "extra": {"membrane": True, "asymmetric": True,
                       "lipids": "POPC:CHL1//POPC:POPE:POPS",
                       "lipid_ratio": "4:1//2:1:1", "lipid_ff": "lipid21",
                       "water": "tip3p", "protein_ff": "ff14SB"}}}}
    text = " ".join(_text(Data(tmp_path, state, "en"), "en")[0])
    assert "outer" not in text and "inner" not in text
    assert "the lower (negative z) leaflet with POPC 4 and CHL1 1" in text


def test_f527_methods_does_not_say_lipid_ext_lipids_were_free(tmp_path):
    """Review: lipid_ext residues are not in lipid21.lib and stay restrained;
    methods must not claim 'not on the lipids' for them."""
    import json

    from molechestra.methods import Data, _text
    d = _run(tmp_path, membrane="POPC:SAPI24")
    state = json.loads((d / "state.json").read_text())
    state["stages"]["tleap"] = {"status": "done", "args": {}, "extra": {
        "membrane": True, "lipids": "POPC:SAPI24", "lipid_ratio": "9:1",
        "lipid_extension": ["SAPI24"], "lipid_ff": "lipid21",
        "water": "tip3p", "protein_ff": "ff14SB"}}
    en = " ".join(_text(Data(d, state, "en"), "en")[0])
    assert "not on the lipids" not in en
    assert "stayed restrained" in en and "SAPI24" in en
