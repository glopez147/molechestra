"""F496: the resumption that molechestra itself recommends built ANOTHER system.

Reproduced on the GPU station (RTX 5080, 2026-12-06): 1AFO in an asymmetric bilayer,
`molechestra all ... --membrane POPC:CHL1//POPC:POPE:POPS --membrane-ratio ...
--replicas 1 --prod-ns 0.1` aborted at tleap on the packing check (F234),
whose message says "resume with: molechestra all --from tleap -o X [other flags]".
`molechestra all --from tleap -o X --membrane-lip-offset 1.5` then finished rc=0 in
3 s with an octahedral WATER box, no membrane, 3 x 50 ns: the arguments were
only stored per COMPLETED stage, so the failed stage (tleap, owner of
--membrane) and the ones that never ran (md-inputs: --replicas, --prod-ns)
left nothing to inherit.

Fix: every run records what it ASKED each stage of its plan for
(`state.data["requested"]`), and a re-entry inherits that request for the
stages that did not complete since; the command line still wins.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from molechestra import cli, pipeline
from molechestra.errors import PreflightError
from molechestra.state import State

DONE_BEFORE_TLEAP = ("separate", "protonate", "ligprep", "recprep", "dock",
                     "param", "placepose", "assemble")


def _state_up_to_assemble(work: Path) -> None:
    """A protein without a ligand prepared up to 'assemble', as F234 leaves
    it: every stage before tleap done, tleap and the rest never completed."""
    work.mkdir(parents=True, exist_ok=True)
    data = {"version": 1, "stages": {}, "meta": {"no_ligand": True}, "seq": 0}
    for i, stage in enumerate(DONE_BEFORE_TLEAP, 1):
        args = {"no_ligand": "True"} if stage in ("separate", "param",
                                                  "assemble") else {}
        if stage == "separate":
            args.update({"chains": "A,B", "no_cofactor": "True"})
        data["stages"][stage] = {"status": "done", "seq": i, "outputs": {},
                                 "args": args}
        data["seq"] = i
    (work / "state.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def runs(monkeypatch):
    """main() without running the stages: keeps, per stage, a snapshot of
    the arguments it got; tleap fails while `fail_tleap` is True."""
    seen: dict = {"fail_tleap": True, "args": {}}

    def _fake_run_stage(stage, ctx):
        seen["args"][stage] = dict(vars(ctx.args))
        if stage == "tleap" and seen["fail_tleap"]:
            raise PreflightError("[membrane] the packing left 8 pair(s) ...")
        ctx.state.record(stage)

    monkeypatch.setattr(pipeline, "run_stage", _fake_run_stage)
    monkeypatch.setattr(pipeline, "check_dock_waters", lambda ctx: None)
    monkeypatch.setattr(cli, "check_dock_waters", lambda ctx: None)
    return seen


MEMBRANE_RUN = ["--membrane", "POPC:CHL1//POPC:POPE:POPS",
                "--membrane-ratio", "4:1//2:1:1",
                "--membrane-lip-offset", "1.2",
                "--replicas", "1", "--prod-ns", "0.1"]


def test_f496_resume_after_tleap_failure_keeps_the_membrane(tmp_path, runs):
    """The reproduction of the GPU station case, through main()."""
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    rc = cli.main(["all", "-o", str(work), "--from", "tleap", *MEMBRANE_RUN])
    assert rc == PreflightError.exit_code

    runs["fail_tleap"] = False
    runs["args"].clear()
    rc = cli.main(["all", "-o", str(work), "--from", "tleap",
                   "--membrane-lip-offset", "1.5"])
    assert rc == 0
    t = runs["args"]["tleap"]
    assert t["membrane"] == "POPC:CHL1//POPC:POPE:POPS"
    assert t["membrane_ratio"] == "4:1//2:1:1"
    assert t["membrane_lip_offset"] == 1.5          # the console wins
    m = runs["args"]["md-inputs"]
    assert m["replicas"] == 1 and isinstance(m["replicas"], int)
    assert m["prod_ns"] == 0.1
    assert m["membrane"] == "POPC:CHL1//POPC:POPE:POPS"


def test_f496_completed_stage_drops_its_request(tmp_path, runs):
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    runs["fail_tleap"] = False
    rc = cli.main(["all", "-o", str(work), "--from", "tleap",
                   "--to", "validate", "--replicas", "2"])
    assert rc == 0
    data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    # done stages carry their args in `stages`; nothing stays pending
    assert "tleap" not in data.get("requested", {})
    assert "validate" not in data.get("requested", {})
    assert data["stages"]["tleap"]["status"] == "done"


def test_f496_request_is_recorded_before_running(tmp_path, runs):
    """The failed stage AND the ones after it keep what they were asked."""
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    cli.main(["all", "-o", str(work), "--from", "tleap", *MEMBRANE_RUN])
    data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    req = data["requested"]
    assert req["tleap"]["args"]["membrane"] == "POPC:CHL1//POPC:POPE:POPS"
    assert req["tleap"]["failed"] is True
    assert req["md-inputs"]["args"]["replicas"] == "1"
    assert "failed" not in req["md-inputs"]           # it never started
    assert "tleap" not in data["stages"]


def test_f496_request_beats_an_older_completed_run(tmp_path, runs):
    """tleap had completed as a water box; a later request for a membrane
    failed. Re-entering repeats the LAST request, not the older system."""
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    runs["fail_tleap"] = False
    assert cli.main(["all", "-o", str(work), "--from", "tleap",
                     "--to", "tleap"]) == 0
    runs["fail_tleap"] = True
    assert cli.main(["all", "-o", str(work), "--from", "tleap",
                     "--to", "tleap", "--membrane", "POPC"]) != 0
    runs["fail_tleap"] = False
    runs["args"].clear()
    assert cli.main(["all", "-o", str(work), "--from", "tleap",
                     "--to", "tleap"]) == 0
    assert runs["args"]["tleap"]["membrane"] == "POPC"


def test_f496_single_stage_subcommand_records_and_inherits(tmp_path, runs):
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    assert cli.main(["tleap", "-o", str(work), "--membrane", "POPC",
                     "--membrane-nloop", "200"]) != 0
    runs["fail_tleap"] = False
    runs["args"].clear()
    assert cli.main(["tleap", "-o", str(work)]) == 0
    assert runs["args"]["tleap"]["membrane"] == "POPC"
    assert runs["args"]["tleap"]["membrane_nloop"] == 200


def test_f496_log_says_which_values_come_from_an_unfinished_request(
        tmp_path, runs, caplog):
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    cli.main(["all", "-o", str(work), "--from", "tleap", *MEMBRANE_RUN])
    runs["fail_tleap"] = False
    with caplog.at_level(logging.INFO, logger="molechestra"):
        assert cli.main(["all", "-o", str(work), "--from", "tleap"]) == 0
    text = caplog.text
    assert "did not complete" in text
    assert "tleap" in text and "md-inputs" in text


def test_f496_resume_message_is_true(tmp_path, runs, caplog):
    """The message after a failure promises that the flags are kept: only
    the ones you change need to be passed."""
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    with caplog.at_level(logging.ERROR, logger="molechestra"):
        cli.main(["all", "-o", str(work), "--from", "tleap", *MEMBRANE_RUN])
    text = caplog.text
    assert "molechestra all --from tleap -o" in text
    assert "[other flags]" not in text
    assert "state.json" in text


def test_f496_record_pops_the_request(tmp_path):
    st = State(tmp_path)
    st.data["requested"] = {"tleap": {"args": {"membrane": "POPC"}},
                            "validate": {"args": {}}}
    st.record("tleap")
    assert "tleap" not in st.data["requested"]
    assert "validate" in st.data["requested"]


def test_f496_legacy_state_reentry_is_announced(tmp_path, runs, caplog):
    """A state.json written before F496 has no `requested`: a stage that
    failed back then left nothing to inherit, and that is said instead of
    silently going back to the defaults."""
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    runs["fail_tleap"] = False
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert cli.main(["all", "-o", str(work), "--from", "tleap",
                         "--to", "validate"]) == 0
    text = caplog.text
    assert "no arguments recorded" in text
    assert "tleap" in text and "validate" in text


def test_f496_no_announcement_once_requests_are_recorded(tmp_path, runs,
                                                         caplog):
    """With a state written by F496 or later, a stage with nothing recorded
    was never asked for: its defaults are the right ones and there is no
    warning (pool copies the base and re-enters every pair this way)."""
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    data["requested"] = {}
    (work / "state.json").write_text(json.dumps(data), encoding="utf-8")
    runs["fail_tleap"] = False
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert cli.main(["all", "-o", str(work), "--from", "tleap",
                         "--to", "validate"]) == 0
    assert "no arguments recorded" not in caplog.text


def test_f496_stage_after_an_unfinished_upstream_request_aborts(tmp_path,
                                                               runs):
    """A water box completed; a later --membrane attempt failed in tleap.
    `molechestra md-inputs` alone would write the inputs (ntp=3, the request's
    --replicas) for the topology of the OLDER tleap: it stops instead."""
    work = tmp_path / "sys"
    _state_up_to_assemble(work)
    runs["fail_tleap"] = False
    assert cli.main(["all", "-o", str(work), "--from", "tleap"]) == 0
    runs["fail_tleap"] = True
    assert cli.main(["all", "-o", str(work), "--from", "tleap",
                     "--membrane", "POPC"]) != 0
    runs["args"].clear()
    rc = cli.main(["md-inputs", "-o", str(work)])
    assert rc == PreflightError.exit_code
    assert "md-inputs" not in runs["args"]
    # going through tleap again is the way out, and it works
    runs["fail_tleap"] = False
    assert cli.main(["all", "-o", str(work), "--from", "tleap"]) == 0
    assert runs["args"]["md-inputs"]["membrane"] == "POPC"


def test_f496_request_outside_the_plan_does_not_leak(tmp_path):
    """Inheritance takes a pending request only for the stages about to
    run; outside the plan, what is on disk (the completed args) rules."""
    from types import SimpleNamespace
    work = tmp_path / "sys"
    work.mkdir()
    st = State(work)
    st.data["stages"]["tleap"] = {"status": "done", "seq": 1, "outputs": {},
                                  "args": {"membrane": None,
                                           "salt_mM": "150.0"}}
    st.data["requested"] = {"tleap": {"args": {"membrane": "POPC",
                                               "salt_mM": "100.0"}}}
    args = cli.build_parser().parse_args(["validate", "-o", str(work)])
    ctx = SimpleNamespace(state=st, args=args, work=work)
    pipeline.inherit_args(ctx, ["validate"], who="validate")
    assert args.membrane is None
    assert args.salt_mM == 150.0
