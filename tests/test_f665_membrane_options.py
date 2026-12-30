"""F665-F668: membrane options taken over from ProPrep's comparison
(docs/comparison_proprep.md).

  * F665: a water other than TIP3P with --membrane only with the explicit
    opt-in --membrane-allow-unvalidated-water, and then declared UNVALIDATED
    in the log, validation.json and methods (Lipid21 was parameterised and
    validated with TIP3P, Dickson et al., JCTC 2022). The model must be one
    of s09_tleap.WATER_MODELS (coherent leaprc + ion set).
  * F666: Lipid17 is not offered (AmberTools 26 keeps it in oldff/).
  * F667: --membrane-dims (packmol-memgen --dims) and the solute-image check
    a fixed box needs.
  * F668: --membrane-time-limit (coreutils `timeout` around packmol-memgen).
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess

import pytest

from molechestra import membrane
from molechestra.errors import PreflightError
from molechestra.methods import Data, _text


def _args(**kw):
    base = {"membrane": "POPC", "membrane_ratio": None, "water": None,
            "box_shape": None, "buffer": None}
    base.update(kw)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------- #
# F665: water                                                                  #
# --------------------------------------------------------------------------- #
def test_f665_other_water_still_aborts_and_names_the_opt_in():
    with pytest.raises(PreflightError,
                       match="--membrane-allow-unvalidated-water"):
        membrane.check_options(_args(water="opc"))


@pytest.mark.parametrize("water", ["spce", "tip4pew", "opc", "opc3"])
def test_f665_opt_in_turns_the_abort_into_a_warning(water, caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        membrane.check_options(_args(
            water=water, membrane_allow_unvalidated_water=True))
    assert "UNVALIDATED" in caplog.text
    assert "10.1021/acs.jctc.1c01217" in caplog.text


@pytest.mark.parametrize("water", ["tip4pd", "fb3", "spceb", "opc3pol"])
def test_f665_opt_in_does_not_open_models_without_a_coherent_ion_set(water):
    # packmol-memgen knows some of them, molechestra has no box + ion frcmod pair
    with pytest.raises(PreflightError, match="WATER_MODELS"):
        membrane.check_options(_args(
            water=water, membrane_allow_unvalidated_water=True))


def test_f665_every_molechestra_water_model_is_accepted_by_packmol_memgen():
    from molechestra.s09_tleap import WATER_MODELS
    assert set(WATER_MODELS) <= set(membrane.MEMGEN_FFWAT)


def test_f665_command_passes_the_real_water_model(tmp_path):
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=tmp_path / "c.pdb", output_pdb=tmp_path / "o.pdb",
                           water="opc")
    assert cmd[cmd.index("--ffwat") + 1] == "opc"


def test_f665_tip3p_has_no_warning_text():
    assert membrane.unvalidated_water_text("tip3p") is None
    assert membrane.unvalidated_water_text("") is None
    assert "OPC" in membrane.unvalidated_water_text("opc")


def _state(water):
    return {"version": 1, "stages": {"tleap": {"status": "done", "args": {},
            "extra": {"membrane": True, "lipids": "POPC", "lipid_ratio": "1",
                      "lipid_ff": "lipid21",
                      "phosphorus_per_leaflet": [100, 100],
                      "prmtop_box": [80.0, 80.0, 100.0],
                      "dims": [80.0, 80.0, 100.0],
                      "n_waters": 9000, "salt_mM": 150.0,
                      "salt_cation": "Na+", "salt_anion": "Cl-",
                      "water": water, "protein_ff": "ff14SB"}}}}


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f665_methods_declares_the_unvalidated_combination(tmp_path, lang):
    text = " ".join(_text(Data(tmp_path, _state("opc"), lang), lang)[0])
    assert ("NO esta validada" if lang == "es" else "NOT validated") in text
    # and it does not claim OPC is the model Lipid21 was validated with
    assert ("el modelo con el que" if lang == "es"
            else "the model Lipid21 was parameterised") not in text


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f665_methods_with_tip3p_is_unchanged(tmp_path, lang):
    text = " ".join(_text(Data(tmp_path, _state("tip3p"), lang), lang)[0])
    assert ("el modelo con el que" if lang == "es"
            else "the model Lipid21 was parameterised") in text
    assert "NOT validated" not in text and "NO esta validada" not in text


# --------------------------------------------------------------------------- #
# F666: Lipid17                                                                #
# --------------------------------------------------------------------------- #
def test_f666_lipid17_is_not_offered(tmp_path):
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=tmp_path / "c.pdb", output_pdb=tmp_path / "o.pdb")
    assert cmd[cmd.index("--fflip") + 1] == "lipid21"
    from molechestra.cli import build_parser
    opts = {o for a in build_parser()._actions for o in a.option_strings}
    assert not any("lipid17" in o or "fflip" in o for o in opts)


# --------------------------------------------------------------------------- #
# F667: fixed box                                                              #
# --------------------------------------------------------------------------- #
def test_f667_dims_reach_packmol_memgen(tmp_path):
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=tmp_path / "c.pdb", output_pdb=tmp_path / "o.pdb",
                           dims=[80.0, 80.0, 100.5])
    i = cmd.index("--dims")
    assert cmd[i + 1:i + 4] == ["80", "80", "100.5"]


@pytest.mark.parametrize("other", [{"membrane_dist": 20.0},
                                   {"membrane_dist_wat": 20.0},
                                   {"membrane_count": "100"},
                                   {"membrane_lip_offset": 1.2}])
def test_f667_dims_refuse_options_they_would_silence(other):
    with pytest.raises(PreflightError, match="F667"):
        membrane.check_options(_args(membrane_dims=[80, 80, 100], **other))


def test_f667_dims_must_be_positive():
    with pytest.raises(PreflightError, match="positive"):
        membrane.check_options(_args(membrane_dims=[80, 0, 100]))


def _pdb(tmp_path, solute_x):
    """A solute (ALA) spanning `solute_x` A in x, 10 in y and z, one lipid
    and one water."""
    rows = [("ALA", 0.0, 0.0, 0.0), ("ALA", solute_x, 10.0, 10.0),
            ("PC", 50.0, 0.0, 0.0), ("WAT", 60.0, 0.0, 0.0)]
    lines = [f"ATOM  {i + 1:5d}  C   {rn:<4s}A{i + 1:4d}    "
             f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
             for i, (rn, x, y, z) in enumerate(rows)]
    p = tmp_path / "packed.pdb"
    p.write_text("\n".join(lines) + "\nEND\n")
    return p


def test_f667_solute_extent_is_rotation_invariant_in_xy(tmp_path):
    # atoms at (0,0) and (30,10): centre (15,5), radius sqrt(250); lipid and
    # water left out
    d = 2 * 250 ** 0.5
    span = membrane.solute_extent(_pdb(tmp_path, 30.0), {"PC"})
    assert span == pytest.approx((d, d, 10.0))


def test_f667_box_too_small_for_the_solute_and_its_image_aborts(tmp_path):
    with pytest.raises(PreflightError, match="periodic image along x, y"):
        membrane.check_fixed_box(_pdb(tmp_path, 30.0), (35.0, 35.0, 80.0),
                                 10.0, dims=[35, 35, 80],
                                 lipid_resnames={"PC"})


def test_f667_box_with_room_passes_and_returns_the_gaps(tmp_path):
    gaps = membrane.check_fixed_box(_pdb(tmp_path, 30.0), (45.0, 80.0, 80.0),
                                    10.0, dims=[45, 80, 80],
                                    lipid_resnames={"PC"})
    d = 2 * 250 ** 0.5
    assert gaps == pytest.approx((45.0 - d, 80.0 - d, 70.0))


# --------------------------------------------------------------------------- #
# F668: time limit                                                             #
# --------------------------------------------------------------------------- #
def test_f668_without_limit_the_command_is_untouched():
    assert membrane.timed("packmol-memgen --x", None) == "packmol-memgen --x"


def test_f668_limit_wraps_in_timeout():
    s = membrane.timed("packmol-memgen --x", 0.5)
    assert "timeout 1800s packmol-memgen --x" in s
    assert "--membrane-time-limit" in s


def test_f668_limit_must_be_positive():
    with pytest.raises(PreflightError, match="F668"):
        membrane.check_options(_args(membrane_time_limit=0))


@pytest.mark.skipif(not (shutil.which("bash") and shutil.which("timeout")),
                    reason="needs bash and coreutils timeout")
def test_f668_the_wrapper_really_stops_and_says_why(tmp_path):
    script = tmp_path / "t.sh"
    script.write_text("set -euo pipefail\n"
                      + membrane.timed("sleep 5", 1 / 3600) + "\n",
                      newline="\n")
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == membrane.TIMEOUT_RC
    assert "did not finish within" in r.stderr
    ok = tmp_path / "ok.sh"
    ok.write_text("set -euo pipefail\n" + membrane.timed("true", 1) + "\n",
                  newline="\n")
    assert subprocess.run(["bash", str(ok)]).returncode == 0


# --------------------------------------------------------------------------- #
# F670: the O-EPW bond of a 4-site water is not a collapsed bond                #
# --------------------------------------------------------------------------- #
class _Res:
    def __init__(self, name, idx):
        self.name, self.idx = name, idx


class _Atom:
    def __init__(self, name, z, res):
        self.name, self.atomic_number, self.residue = name, z, res


class _Bond:
    def __init__(self, a, b, d):
        self.atom1, self.atom2, self._d = a, b, d

    def measure(self):
        return self._d


class _Top:
    def __init__(self, bonds):
        self._st = type("St", (), {"bonds": bonds})()

    def structure(self):
        return self._st


def test_f670_opc_extra_point_is_not_a_collapsed_bond():
    # measured on the GPU station (RTX 5080; 1AFO + POPC + OPC): tleap puts
    # EPW 0.159 A from O, which is the OPC geometry, and validate aborted
    # on 7952 "bonds"
    from molechestra.s10_validate import _collapsed_bonds
    wat = _Res("WAT", 0)
    o, ep = _Atom("O", 8, wat), _Atom("EPW", 0, wat)
    lig = _Res("LIG", 1)
    c, h = _Atom("C1", 6, lig), _Atom("H1", 1, lig)
    out = _collapsed_bonds(None, None, {}, top=_Top([_Bond(o, ep, 0.159),
                                                     _Bond(c, h, 0.0)]))
    assert [b["b"] for b in out] == ["LIG2@H1"]


# --------------------------------------------------------------------------- #
# F665 review (blocking): with OPC/OPC3 the ions are Li/Merz, not JC            #
# --------------------------------------------------------------------------- #
def test_f665_anionic_warning_names_the_ions_really_loaded():
    c = membrane.parse_composition("POPS", None)
    charges = {"POPS": -1}
    jc = membrane.counterion_warning(c, charges)
    assert "Joung-Cheatham ions molechestra uses" in jc
    lm = membrane.counterion_warning(c, charges, water="opc")
    assert "ionslm_126_opc" in lm
    assert "Joung-Cheatham ions molechestra uses" not in lm


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f665_methods_anionic_bilayer_with_opc_does_not_claim_jc(tmp_path,
                                                                  lang):
    st = _state("opc")
    st["stages"]["tleap"]["extra"]["fully_anionic"] = True
    text = " ".join(_text(Data(tmp_path, st, lang), lang)[0])
    assert ("se simulo con los iones de Joung-Cheatham" if lang == "es"
            else "was simulated with the Joung-Cheatham ions") not in text
    assert "Li/Merz" in text


def test_f668_time_limit_is_not_a_stage_arg_but_is_an_orphan_flag():
    # review: changing only the time limit must not rebuild the bilayer
    from molechestra.state import STAGE_ARGS
    assert "membrane_time_limit" not in STAGE_ARGS["tleap"]
    assert "membrane_time_limit" in membrane.SUBFLAGS


# --------------------------------------------------------------------------- #
# F671: a fixed-count nargs flag inherited from state.json / --config           #
# --------------------------------------------------------------------------- #
def _dims_action():
    from molechestra.cli import build_parser
    for a in build_parser()._actions:
        if "--membrane-dims" in a.option_strings:
            return a
    for sub in build_parser()._subparsers._group_actions[0].choices.values():
        for a in sub._actions:
            if "--membrane-dims" in a.option_strings:
                return a
    raise AssertionError("no --membrane-dims")


@pytest.mark.parametrize("raw", ['["70.0", "70.0", "95.0"]', [70, 70, 95]])
def test_f671_membrane_dims_survive_the_state_json_round_trip(raw):
    # measured on the GPU station: `molechestra validate` on a dir built with
    # --membrane-dims aborted with "could not convert string to float:
    # '["70.0", "70.0", "95.0"]'"
    from molechestra.config import coerce
    assert coerce(_dims_action(), raw, origin="state.json") == [70.0, 70.0,
                                                                  95.0]


# --------------------------------------------------------------------------- #
# F673: with --membrane-dims the packing advice must not suggest what aborts    #
# --------------------------------------------------------------------------- #
def test_f673_packing_advice_with_dims_does_not_send_to_offset_or_dist(
        tmp_path):
    # measured on the GPU station (1AFO + POPC, --membrane-dims 84 84 95
    # --membrane-pbc): 58 pairs below 1.5 A, and the advice told to retry with
    # --membrane-lip-offset and --membrane-dist, both refused with dims
    rows = [("ALA", 0.0, 0.0, 0.0), ("WAT", 0.5, 0.0, 0.0)]
    lines = [f"ATOM  {i + 1:5d}  O   {rn:<4s}A{i + 1:4d}    "
             f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O"
             for i, (rn, x, y, z) in enumerate(rows)]
    pdb = tmp_path / "packed.pdb"
    pdb.write_text("\n".join(lines) + "\nEND\n")
    import unittest.mock as um
    with um.patch.object(membrane, "lipid_residues", return_value=set()):
        with pytest.raises(PreflightError) as e:
            membrane.check_packing(pdb, tmp_path / "packmol.log", pbc=True,
                                   dims=[84, 84, 95])
    msg = str(e.value)
    assert "--membrane-dims" in msg
    assert "Retry with --membrane-lip-offset" not in msg
    assert "give it more room with --membrane-dist" not in msg


@pytest.mark.parametrize("pbc", [False, True])
def test_f673_dims_advice_names_its_system_reproducibility_and_pbc(pbc):
    """What the advice DOES say (F673 review): the composition the lever was
    measured on, that offset 1.2 did not always pack 1AFO + POPC clean
    (sys_opc: 5 pairs below 1.5 A, n = 1) naming how the two runs differed
    and without claiming run-to-run noise (scientific review), and that
    --membrane-pbc can go with --membrane-dims (and whether this run already
    used it)."""
    msg = membrane._dims_advice([84, 84, 95], None, pbc=pbc)
    assert "--membrane-dims 84 84 95" in msg
    # the composition the measured lever comes from
    assert "POPC:CHL1//POPC:POPE:POPS" in msg
    assert "--membrane-lip-offset 1.2" in msg and "--membrane-nloop 200" in msg
    # 1AFO + POPC: clean with a fixed 70 x 70 x 95 box, 5 pairs without it
    assert "5 pairs below 1.5 A" in msg
    assert "70 x 70 x 95" in msg
    assert "cause not measured" in msg
    assert "not reproducible" not in msg
    # --membrane-pbc is compatible with dims, and its measurement is quoted
    assert "--membrane-pbc" in msg
    assert "58 pairs below 1.5 A" in msg
    assert ("This run already used --membrane-pbc." in msg) is pbc
    assert "drop --membrane-dims" in msg


def test_f673_check_packing_passes_pbc_to_the_dims_advice(tmp_path):
    rows = [("ALA", 0.0, 0.0, 0.0), ("WAT", 0.5, 0.0, 0.0)]
    lines = [f"ATOM  {i + 1:5d}  O   {rn:<4s}A{i + 1:4d}    "
             f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O"
             for i, (rn, x, y, z) in enumerate(rows)]
    pdb = tmp_path / "packed.pdb"
    pdb.write_text("\n".join(lines) + "\nEND\n")
    import unittest.mock as um
    with um.patch.object(membrane, "lipid_residues", return_value=set()):
        with pytest.raises(PreflightError) as e:
            membrane.check_packing(pdb, tmp_path / "packmol.log", pbc=True,
                                   dims=[84, 84, 95])
    assert "This run already used --membrane-pbc." in str(e.value)
