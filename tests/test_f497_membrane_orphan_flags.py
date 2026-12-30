"""F497-F499: the --membrane-* options.

F497  --membrane-lip-offset (and every other --membrane-*) without --membrane
      was ignored in silence: `membrane.check_options` returned at once when
      there was no --membrane. On the GPU station (RTX 5080, 2026-12-06)
      that turned `all --from tleap --membrane-lip-offset 1.5` into a
      water box.
F498  the F234 packing message recommended "--membrane-lip-offset 1.2" to a
      run that had ALREADY used 1.2 (1AFO in POPC:CHL1//POPC:POPE:POPS, 8
      pairs < 1.5 A left, the worst 0.96 A).
F499  --membrane-count was not in STAGE_ARGS['tleap']: never recorded, never
      inherited and changing it did not re-run tleap.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import cli, membrane, pipeline
from molechestra.errors import PreflightError
from molechestra.state import STAGE_ARGS


def _parser_membrane_dests() -> set:
    from molechestra.config import parser_actions
    return {d for d in parser_actions() if d.startswith("membrane_")}


# --------------------------------------------------------------------------- #
# one source of truth                                                          #
# --------------------------------------------------------------------------- #
def test_f497_subflags_are_exactly_the_parser_membrane_options():
    assert set(membrane.SUBFLAGS) == _parser_membrane_dests()


def test_f499_every_membrane_option_is_a_tleap_stage_arg():
    tleap = set(STAGE_ARGS["tleap"])
    assert "membrane" in tleap
    from molechestra.state import MEMBRANE_MD_OPTIONS, MEMBRANE_OPTIONS
    assert set(MEMBRANE_OPTIONS) <= tleap
    assert "membrane_count" in tleap
    # F566: the MD options of a bilayer belong to md-inputs, not to tleap
    assert not set(MEMBRANE_MD_OPTIONS) & tleap
    assert set(MEMBRANE_MD_OPTIONS) <= set(STAGE_ARGS["md-inputs"])


# --------------------------------------------------------------------------- #
# F497: orphan options abort                                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dest,value", [
    ("membrane_lip_offset", 1.5), ("membrane_ratio", "4:1"),
    ("membrane_count", "10:2"), ("membrane_dist", 15.0),
    ("membrane_dist_wat", 17.5), ("membrane_nloop", 200),
    ("membrane_preoriented", True), ("membrane_eq_ns", 5.0)])
def test_f497_each_orphan_option_aborts(dest, value):
    a = SimpleNamespace(membrane=None, **{dest: value})
    with pytest.raises(PreflightError) as e:
        membrane.check_orphan_options(a)
    msg = str(e.value)
    assert "--" + dest.replace("_", "-") in msg
    assert "--membrane " in msg or "--membrane." in msg or \
        "without --membrane" in msg


def test_f497_with_membrane_nothing_aborts():
    a = SimpleNamespace(membrane="POPC", membrane_lip_offset=1.5,
                        membrane_preoriented=True)
    membrane.check_orphan_options(a)


def test_f497_switched_off_store_true_is_not_an_orphan():
    a = SimpleNamespace(membrane=None, membrane_preoriented=False)
    membrane.check_orphan_options(a)


def test_f497_orphan_inherited_from_state_only_warns(caplog):
    """An orphan that a previous run stored (it was ignored back then) cannot
    be taken back from the console: aborting would lock the work dir. It is
    said, not obeyed."""
    a = SimpleNamespace(membrane=None, membrane_nloop=200)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        membrane.check_orphan_options(a, from_state={"membrane_nloop"})
    assert "--membrane-nloop" in caplog.text
    assert "ignored" in caplog.text


@pytest.fixture
def no_stages(monkeypatch):
    ran: list = []
    monkeypatch.setattr(pipeline, "run_stage",
                        lambda stage, ctx: ran.append(stage))
    monkeypatch.setattr(pipeline, "check_dock_waters", lambda ctx: None)
    monkeypatch.setattr(cli, "check_dock_waters", lambda ctx: None)
    return ran


def test_f497_inherited_orphan_does_not_lock_the_work_dir(tmp_path,
                                                          no_stages):
    """Through main(): an orphan stored by an earlier run only warns."""
    work = tmp_path / "w"
    work.mkdir()
    data = {"version": 1, "meta": {"no_ligand": True}, "seq": 1,
            "requested": {},
            "stages": {"tleap": {"status": "done", "seq": 1, "outputs": {},
                                 "args": {"no_ligand": "True",
                                          "membrane_nloop": "200"}}}}
    (work / "state.json").write_text(json.dumps(data), encoding="utf-8")
    rc = cli.main(["all", "-o", str(work), "--from", "validate",
                   "--to", "validate"])
    assert rc == 0
    assert no_stages == ["validate"]


def test_f497_all_aborts_before_any_stage(tmp_path, no_stages):
    rc = cli.main(["all", "-o", str(tmp_path / "w"), "--no-ligand",
                   "--structure", "x.cif", "--membrane-lip-offset", "1.5"])
    assert rc == PreflightError.exit_code
    assert no_stages == []


def test_f497_single_stage_aborts(tmp_path, no_stages):
    rc = cli.main(["tleap", "-o", str(tmp_path / "w"),
                   "--membrane-nloop", "200"])
    assert rc == PreflightError.exit_code
    assert no_stages == []


def test_f497_gpu_station_legacy_resume_aborts(tmp_path, no_stages):
    """The work dir of the GPU station was written before F496 (no `requested`):
    --membrane cannot be recovered from it. `--membrane-lip-offset 1.5` alone
    must stop, not build a water box."""
    work = tmp_path / "sys"
    work.mkdir()
    data = {"version": 1, "meta": {"no_ligand": True}, "seq": 1,
            "stages": {"assemble": {"status": "done", "seq": 1,
                                    "outputs": {},
                                    "args": {"no_ligand": "True"}}}}
    (work / "state.json").write_text(json.dumps(data), encoding="utf-8")
    rc = cli.main(["all", "-o", str(work), "--from", "tleap",
                   "--membrane-lip-offset", "1.5"])
    assert rc == PreflightError.exit_code
    assert no_stages == []


# --------------------------------------------------------------------------- #
# F498: the packing message                                                    #
# --------------------------------------------------------------------------- #
def test_f498_advice_without_offset_quotes_the_measurement_and_dilution():
    """F510: --membrane-lip-offset dilutes and the message says so; F565
    brought the recommendation back with its measurement (see
    tests/test_f565_lip_offset_advice.py)."""
    text = membrane.lip_offset_advice(None)
    assert "**--membrane-lip-offset" not in text
    assert "1AFO" in text and "1.2" in text
    assert "dilut" in text.lower()


def test_f498_advice_after_the_measured_value_does_not_repeat_it():
    text = membrane.lip_offset_advice(1.2)
    assert "used --membrane-lip-offset 1.2" in text
    assert "try --membrane-lip-offset 1.2" not in text.lower()


def test_f498_advice_below_the_measured_value_says_both(tmp_path):
    text = membrane.lip_offset_advice(1.1)
    assert "1.1" in text and "1.2" in text


def _pdb(tmp_path: Path) -> Path:
    """Two heavy atoms of DIFFERENT lipids 0.96 A apart (the worst contact
    of the GPU station run); same column layout as tests/test_membrane.py."""
    def atom(serial, resname, resseq, z):
        return ("ATOM  " + f"{serial:>5}" + " " + f"{'C12':<4}" + " "
                + f"{resname:<4}" + "A" + f"{resseq:>4}" + " " + "   "
                + f"{0.0:8.3f}{0.0:8.3f}{z:8.3f}" + f"{1.0:6.2f}{0.0:6.2f}"
                + " " * 10 + f"{'C':>2}")
    p = tmp_path / "packed.pdb"
    p.write_text(atom(1, "OL", 1, 0.0) + "\n" + atom(2, "OL", 2, 0.96)
                 + "\nEND\n", encoding="utf-8")
    return p


def test_f498_check_packing_says_the_offset_it_used(tmp_path):
    log = tmp_path / "packmol.log"
    log.write_text("ok\n", encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        membrane.check_packing(_pdb(tmp_path), log, lip_offset=1.2)
    msg = str(e.value)
    assert "used --membrane-lip-offset 1.2" in msg
    assert "**--membrane-lip-offset 1.2**" not in msg
    assert "--membrane-dist" in msg               # the other way out


def test_f498_validate_hint_says_the_offset_it_used():
    from molechestra import s10_validate
    hint = s10_validate._overlap_hint(39, 39, lip_offset=1.2)
    assert "used --membrane-lip-offset 1.2" in hint


def test_f499_preflight_reads_membrane_count(monkeypatch):
    """The tleap preflight built the composition with --membrane-ratio only:
    `--membrane POPC:CHL1 --membrane-count 40:10` aborted saying that no
    --membrane-ratio was passed."""
    from molechestra import preflight
    monkeypatch.setattr(preflight, "check_env", lambda strict=False: None)
    monkeypatch.setattr(preflight, "check_binaries", lambda b: None)
    monkeypatch.setattr(preflight, "check_modules", lambda m: None)
    monkeypatch.setattr(preflight, "check_amber", lambda: None)
    # F760: PPM3 (the default orientation, F745) is checked too
    from molechestra import membrane_orient
    monkeypatch.setattr(membrane_orient, "ppm3_binary", lambda: "immers")
    monkeypatch.setattr(membrane, "available_charges",
                        lambda: {"POPC": 0, "CHL1": 0})
    monkeypatch.setattr(membrane, "lipnum_supported", lambda: (True, ""))
    seen = {}
    monkeypatch.setattr(membrane, "validate",
                        lambda comp, charges: seen.setdefault("comp", comp))
    args = SimpleNamespace(membrane="POPC:CHL1", membrane_ratio=None,
                           membrane_count="40:10", water=None,
                           box_shape=None, buffer=None, hmr=False)
    preflight.for_stage("tleap", args=args)
    assert seen["comp"].lipids == ("POPC", "CHL1") or \
        list(seen["comp"].lipids) == ["POPC", "CHL1"]
