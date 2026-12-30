"""`--exclude-ligand` split in two: measurement and physics (F446-F449).

Until 2026-11-27 ONE flag did two unrelated jobs (F421):

  * it chose the SCOPE OF THE MEASUREMENT in `analyze` (that ligand stops
    defining the binding site and cannot be the analyte), and
  * it changed the PHYSICS OF THE EQUILIBRATION in `md-inputs` (that ligand
    left the `restraintmask`, so it moved freely during minimisation, heating
    and equilibration while the rest of the solute was held).

A choice of analysis must not change the ensemble that is sampled, so the two
are now separate flags:

  * F446: `--exclude-ligand` keeps ONLY the measurement; `--unrestrained-ligand`
    takes ONLY the restraints.
  * F447: a run made before the split wrote `exclude_ligand` in the `md-inputs`
    entry of `state.json`, where it meant the restraints. Re-entering must not
    change the protocol in silence: the key is migrated to the new flag (the
    .in files come out identical) and it is said out loud, because the
    measurement half does NOT travel with it.
  * F448: the guards of the old flag hold for the new one (it has to be a
    ligand of this system, and its resname has to exist in the prmtop: a mask
    only frees what it NAMES, review R3 of 2026-11-26).
  * F449: the new flag is part of the identity of `md-inputs` and the old one
    is not, or a re-entry would write another protocol.

Pure Python: neither AmberTools nor RDKit are needed.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pytest

from molechestra import cli, multilig, pipeline
from molechestra.errors import PreflightError

RESNAMES = ("ALA",) * 4 + ("NDP", "LIG", "ETH", "WAT")


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _prmtop(work, resnames, name="S.prmtop"):
    """A minimal prmtop: only RESIDUE_LABEL, which is what the masks read."""
    work.mkdir(parents=True, exist_ok=True)
    p = work / name
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG TITLE", "%FORMAT(20a4)", "fake",
             "%FLAG POINTERS", "%FORMAT(10I8)", "       1",
             "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    row = ""
    for i, r in enumerate(resnames):
        row += f"{r:<4}"
        if (i + 1) % 20 == 0:
            lines.append(row)
            row = ""
    if row:
        lines.append(row)
    lines += ["%FLAG RADIUS_SET", "%FORMAT(1a80)", "modified"]
    p.write_text("\n".join(lines) + "\n")
    return p


def _system(tmp_path, resnames=RESNAMES):
    work = tmp_path / "S"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames), name="S.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    return work


def _cfg(work, *argv):
    from molechestra.s12_analyze import _build_cfg
    args = cli.build_parser().parse_args(
        ["analyze", "-o", str(work), "--ref", "first", "--cpptraj", "cpptraj",
         "--cof-resname", "NDP", *argv])
    cfg = _build_cfg(pipeline.make_ctx(args))
    cfg.trajs = [[work / "rep1" / "md.nc"]]
    return cfg


def _two(work, *argv):
    """The two-ligand system (LIG + ETH)."""
    return _cfg(work, "--extra-ligand", "CCO:ETH", *argv)


def _md_inputs(work, *argv):
    """Runs `md-inputs` the way the console does -parser, `make_ctx` and the
    re-entry through `inherit_args`- and returns the restraintmask of eq1.in,
    which is where the positional restraints are written."""
    from molechestra.s11_mdinputs import md_inputs
    args = cli.build_parser().parse_args(
        ["md-inputs", "-o", str(work), "--system-name", "SYS",
         "--prod-ns", "1", "--replicas", "1", "--engine", "sander",
         "--extra-ligand", "CCO:ETH", *argv])
    ctx = pipeline.make_ctx(args)
    pipeline.inherit_args(ctx, ["md-inputs"], who="md-inputs")
    md_inputs(ctx)
    return (Path(work) / "eq1.in").read_text().split(
        "restraintmask='", 1)[1].split("'", 1)[0]


# --------------------------------------------------------------------------- #
# F446: one flag, one job                                                      #
# --------------------------------------------------------------------------- #
def test_f446_exclude_ligand_no_longer_touches_the_restraint_mask(tmp_path):
    """The whole point of the split: choosing what is MEASURED cannot change
    the ensemble that is sampled."""
    assert _md_inputs(tmp_path, "--exclude-ligand", "ETH") == "!:WAT,Na+,Cl-"


def test_f446_the_new_flag_is_what_frees_the_ligand(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        mask = _md_inputs(tmp_path, "--unrestrained-ligand", "ETH")
    assert mask == "!:WAT,Na+,Cl-,ETH"
    assert "--unrestrained-ligand" in caplog.text
    assert "ETH" in caplog.text and "restrain" in caplog.text.lower()


def test_f446_the_new_flag_does_not_change_what_analyze_measures(tmp_path):
    """The other half of the split: leaving a ligand unrestrained is a
    decision about the MD, and it must not quietly drop it from the site or
    from the choice of analyte."""
    work = _system(tmp_path)
    cfg = _two(work, "--unrestrained-ligand", "ETH", "--analyze-ligand", "LIG")
    assert cfg.excluded_ligands == []
    assert cfg.topo.mask_ligand_set == ":6-7"      # ETH still defines the site


def test_f446_the_two_flags_can_be_used_together(tmp_path):
    """The old behaviour is still expressible: both flags on the same ligand."""
    work = _system(tmp_path)
    cfg = _two(work, "--exclude-ligand", "ETH", "--unrestrained-ligand", "ETH")
    assert cfg.excluded_ligands == ["ETH"]
    assert cfg.topo.mask_ligand_set == ":6"
    assert _md_inputs(tmp_path / "md", "--exclude-ligand", "ETH",
                      "--unrestrained-ligand", "ETH") == "!:WAT,Na+,Cl-,ETH"


def test_f446_the_flags_are_parsed_and_repeatable():
    args = cli.build_parser().parse_args(
        ["md-inputs", "--unrestrained-ligand", "ETH",
         "--unrestrained-ligand", "IPR", "--exclude-ligand", "ETH"])
    assert args.unrestrained_ligand == ["ETH", "IPR"]
    assert args.exclude_ligand == ["ETH"]


# --------------------------------------------------------------------------- #
# F447: a run made BEFORE the split                                            #
# --------------------------------------------------------------------------- #
def _old_state(work) -> Path:
    """`state.json` of a run made when ONE flag did both jobs."""
    work.mkdir(parents=True, exist_ok=True)
    p = work / "state.json"
    p.write_text(json.dumps({
        "version": 1, "meta": {},
        "stages": {"md-inputs": {"status": "done", "seq": 1,
                                 "args": {"exclude_ligand": '["ETH"]',
                                          "resname": "LIG",
                                          "replicas": "1"}}},
    }), encoding="utf-8")
    return p


def test_f447_an_old_state_is_migrated_to_the_new_flag(tmp_path, caplog):
    from molechestra.state import State
    _old_state(tmp_path)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        st = State(tmp_path)
    stored = st.data["stages"]["md-inputs"]["args"]
    assert stored.get("unrestrained_ligand") == '["ETH"]'
    assert "exclude_ligand" not in stored
    # it is NOT a spelling change: it has to say what moved and what did not
    assert "--exclude-ligand" in caplog.text
    assert "--unrestrained-ligand" in caplog.text


def test_f447_the_migrated_state_writes_the_same_restraint_mask(tmp_path):
    """A re-entry has to reproduce the protocol the run was made with, byte
    for byte: that is why the key is migrated instead of just warning."""
    _old_state(tmp_path)
    assert _md_inputs(tmp_path) == "!:WAT,Na+,Cl-,ETH"


def test_f447_md_inputs_says_the_old_flag_no_longer_frees_anything(
        tmp_path, caplog):
    """An old command line (or an old --config) repeated by hand: the flag is
    still valid, but it does not do what it used to."""
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _md_inputs(tmp_path, "--exclude-ligand", "ETH")
    assert "--unrestrained-ligand" in caplog.text
    assert "--exclude-ligand" in caplog.text


def test_f447_nothing_is_said_when_the_new_flag_is_the_one_used(
        tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _md_inputs(tmp_path, "--exclude-ligand", "ETH",
                   "--unrestrained-ligand", "ETH")
    assert "no longer" not in caplog.text.lower()


def test_f447_the_migration_does_not_make_md_inputs_look_changed(tmp_path):
    """A migrated key must not read as 'the arguments changed': with
    --skip-existing that would re-run `md-inputs` and rewrite the protocol of
    a finished run for no reason at all.

    And typing --exclude-ligand again must not either: since F446 it is not
    part of the identity of the stage."""
    _old_state(tmp_path)
    for extra in ([], ["--exclude-ligand", "ETH"]):
        args = cli.build_parser().parse_args(
            ["all", "-o", str(tmp_path), "--extra-ligand", "CCO:ETH", *extra])
        ctx = pipeline.make_ctx(args)
        pipeline.inherit_args(ctx, ["md-inputs"], who="all")
        assert args.unrestrained_ligand == ["ETH"]     # inherited
        same, reason = ctx.state.args_unchanged("md-inputs", args)
        assert same, reason


# --------------------------------------------------------------------------- #
# F448: the guards of the old flag hold for the new one                        #
# --------------------------------------------------------------------------- #
def test_f448_a_resname_that_is_not_in_the_prmtop_aborts(tmp_path):
    """R3 of the review of 2026-11-26: the mask only frees what it NAMES, so
    a resname that is not in the topology would free nothing while the log
    said the opposite (same criterion as F383, which measures)."""
    _prmtop(tmp_path, ["ALA", "LIG", "WAT"], name="SYS.prmtop")   # no ETH
    with pytest.raises(PreflightError, match="(?i)no residue with that name"):
        _md_inputs(tmp_path, "--unrestrained-ligand", "ETH")


def test_f448_it_has_to_be_a_ligand_of_this_system(tmp_path):
    with pytest.raises(PreflightError, match="LIG, ETH"):
        multilig.unrestrained(
            argparse.Namespace(unrestrained_ligand=["NDP"]), ["LIG", "ETH"])
    assert multilig.unrestrained(
        argparse.Namespace(unrestrained_ligand=["eth"]),
        ["LIG", "ETH"]) == ["ETH"]


def test_f448_freeing_every_ligand_is_allowed(tmp_path):
    """`--exclude-ligand` aborts when it leaves nothing to measure. There is
    no such thing here: a system whose every ligand relaxes freely while the
    protein is held is a legitimate protocol, so nothing is invented."""
    assert multilig.unrestrained(
        argparse.Namespace(unrestrained_ligand=["LIG", "ETH"]),
        ["LIG", "ETH"]) == ["LIG", "ETH"]


# --------------------------------------------------------------------------- #
# F449: identity of the stage, export and docs                                 #
# --------------------------------------------------------------------------- #
def test_f449_the_new_flag_is_the_identity_of_md_inputs_and_the_old_is_not():
    """It changes the restraintmask of every .in file. `--exclude-ligand` no
    longer does, so re-deciding what `analyze` measures must not re-run
    `md-inputs`."""
    from molechestra.state import STAGE_ARGS
    assert "unrestrained_ligand" in STAGE_ARGS["md-inputs"]
    assert "exclude_ligand" not in STAGE_ARGS["md-inputs"]


def test_f449_md_inputs_records_what_it_left_free(tmp_path):
    """`export` reproduces the protocol from this key (OpenMM/GROMACS)."""
    from molechestra.state import State
    _md_inputs(tmp_path, "--unrestrained-ligand", "ETH")
    extra = State(tmp_path).data["stages"]["md-inputs"]["extra"]
    assert extra["unrestrained_ligands"] == ["ETH"]
    assert extra["restraintmask"] == "!:WAT,Na+,Cl-,ETH"


def test_f449_the_manual_no_longer_says_the_same_flag_does_both():
    txt = Path(__file__).resolve().parents[1].joinpath(
        "MANUAL.md").read_text(encoding="utf-8")
    assert "In `md-inputs` the same flag takes it out of the positional" \
        not in txt


# --------------------------------------------------------------------------- #
# What the split broke on the way out (scientific review of 2026-11-28)        #
# --------------------------------------------------------------------------- #
def test_f446_the_measurement_choice_survives_in_state_json(tmp_path):
    """BLOCKING. Before the split the choice of what is measured survived on
    disk BY ACCIDENT: it was in STAGE_ARGS['md-inputs'], and `inherit_args`
    hands back every stored stage. Taking it out of there left it with no home
    at all, so `molechestra all --exclude-ligand ETH` followed months later by a
    bare `molechestra analyze -o SYS` measured ANOTHER thing - another binding
    site, and another MM/GBSA mask with --mmgbsa-extra-ligand ligand - without
    one word.

    The state has to carry it ('the state between stages are files on disk',
    PROJECT 2), so it goes to `meta`, not to the identity of the stage:
    deciding again what to measure must still not re-run `md-inputs`.
    """
    from molechestra.state import State
    work = _system(tmp_path)
    _md_inputs(work, "--exclude-ligand", "ETH")
    assert State(work).data["meta"]["excluded_ligands"] == ["ETH"]
    cfg = _cfg(work, "--extra-ligand", "CCO:ETH")   # nothing on the console
    assert cfg.excluded_ligands == ["ETH"]
    assert cfg.topo.mask_ligand_set == ":6"


def test_f446_the_recorded_choice_does_not_silence_a_contradiction(tmp_path):
    """`--analyze-ligand ETH` on a system that recorded ETH as left out is the
    abort of F421, not a silent contradiction."""
    work = _system(tmp_path)
    _md_inputs(work, "--exclude-ligand", "ETH")
    with pytest.raises(PreflightError, match="--exclude-ligand"):
        _two(work, "--analyze-ligand", "ETH")


def test_f447_the_migration_keeps_both_halves_of_the_old_flag(tmp_path):
    """BLOCKING. `split_flags` popped the old key and the warning fired once:
    the first stage that recorded anything rewrote `state.json` without it, so
    the only record that the old run left ETH out of the MEASUREMENT was gone
    for good - and a warning lost in a `nohup` log is not a record.

    The old key meant BOTH things, so it is migrated to BOTH places."""
    from molechestra.state import State
    _old_state(tmp_path)
    st = State(tmp_path)
    assert st.data["stages"]["md-inputs"]["args"][
        "unrestrained_ligand"] == '["ETH"]'
    assert st.data["meta"]["excluded_ligands"] == ["ETH"]
    st.save()
    again = State(tmp_path)                      # idempotent, nothing is lost
    assert again.data["meta"]["excluded_ligands"] == ["ETH"]
    assert "exclude_ligand" not in again.data["stages"]["md-inputs"]["args"]


def test_f448_an_exclude_ligand_typo_still_aborts_early(tmp_path):
    """R1 of the review: `md-inputs` stopped calling `multilig.excluded`, so a
    typo in `molechestra all --exclude-ligand ZZZ` was no longer caught during the
    preparation. It was printed raw in a warning and only blew up at
    `analyze`, after the whole preparation and the GPU ('fail early')."""
    with pytest.raises(PreflightError, match="LIG, ETH"):
        _md_inputs(tmp_path, "--exclude-ligand", "ZZZ")


def test_f446_methods_declares_the_unrestrained_ligand(tmp_path):
    """BLOCKING. `methods` said 'with positional restraints on the solute'
    with no exception but the crystal waters of F383. That text is what gets
    published: it was describing a protocol that was not the one that ran."""
    from molechestra import methods
    from molechestra.state import State
    work = tmp_path / "S"
    _md_inputs(work, "--unrestrained-ligand", "ETH")
    for lang in ("en", "es"):
        txt = " ".join(methods._text(
            methods.Data(work, State(work).data, lang), lang)[0])
        assert "ETH" in txt
        low = txt.lower()
        assert ("without positional restraints" in low
                or "sin restraints posicionales" in low)


def _meta_set(work, **kw):
    """A state that declares the set the way `ligprep` does, with no console
    flag: that is the real route months later."""
    from molechestra.state import State
    st = State(work)
    st.data["meta"].update(
        {"extra_ligands": [{"resname": "ETH", "smiles": "CCO"}]}, **kw)
    st.save()


def test_f446_deciding_at_analyze_time_is_recorded_too(tmp_path):
    """Same failure mode as the blocking one, on the path that matters most
    for a MEASUREMENT choice: deciding it AFTER the MD.

    `analyze --exclude-ligand ETH` wrote nothing, so the next `analyze` on the
    same directory measured something else without a word. Worse, with a value
    already recorded the console won for one run and the old one came back for
    the next: two runs in a row measuring differently depending on whether the
    flag was repeated."""
    from molechestra.state import State
    work = _system(tmp_path)
    _meta_set(work)
    assert _cfg(work, "--exclude-ligand", "ETH").excluded_ligands == ["ETH"]
    assert State(work).data["meta"]["excluded_ligands"] == ["ETH"]
    assert _cfg(work).excluded_ligands == ["ETH"]          # nothing repeated
    # the console still wins, and it wins for the NEXT run too
    assert _cfg(work, "--exclude-ligand", "LIG").excluded_ligands == ["LIG"]
    assert _cfg(work).excluded_ligands == ["LIG"]


def test_f446_none_puts_every_ligand_back_into_the_measurement(tmp_path):
    """Once recorded there was no way back from the console: the preparation
    fixed the analyst's measurement, which is the coupling F446 broke. `none`
    is the escape, and it is recorded like any other choice."""
    from molechestra.state import State
    work = _system(tmp_path)
    _meta_set(work)
    _cfg(work, "--exclude-ligand", "ETH")
    cfg = _cfg(work, "--exclude-ligand", "none", "--analyze-ligand", "each")
    assert cfg.excluded_ligands == []
    assert cfg.topo.mask_ligand_set == ":6-7"
    assert State(work).data["meta"]["excluded_ligands"] == []
    assert _cfg(work, "--analyze-ligand", "each").excluded_ligands == []


def test_f446_a_recorded_name_that_is_not_a_ligand_now_is_not_silent(
        tmp_path, caplog):
    """The filter does not only fire when the system was rebuilt with other
    ligands: it fires whenever the SET is not known, and then the run measures
    something else. Dropping that in silence is the very thing F446 is about
    (review of 2026-11-28, answer to question 2)."""
    from molechestra.state import State
    work = _system(tmp_path)
    st = State(work)                     # recorded, but the SET is not known
    st.data["meta"]["excluded_ligands"] = ["ETH"]
    st.save()
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        caplog.clear()
        cfg = _cfg(work)                 # no --extra-ligand: ETH is unknown
    assert cfg.excluded_ligands == []
    assert "ETH" in caplog.text and "state.json" in caplog.text


def test_f446_methods_agrees_in_number_and_says_which_stages(tmp_path):
    """Two ligands gave 'The ligand ETH and IPR was simulated'; and 'during
    the equilibration' is not exact, because the last stage holds nothing (the
    crystal-water sentence of F383 already says 'with weight > 0')."""
    from molechestra import methods
    from molechestra.state import State
    work = tmp_path / "S"
    _md_inputs(work, "--extra-ligand", "CC(C)O:IPR",
               "--unrestrained-ligand", "ETH", "--unrestrained-ligand", "IPR")
    for lang in ("en", "es"):
        txt = " ".join(methods._text(
            methods.Data(work, State(work).data, lang), lang)[0])
        assert ("The ligands ETH and IPR were simulated" in txt
                or "Los ligandos ETH y IPR se simularon" in txt)
        assert "weight > 0" in txt or "peso > 0" in txt


def test_f447_the_migration_only_claims_what_it_carried(tmp_path, caplog):
    """`split_flags` appended to `moved` even when the other half could not be
    copied, so the warning said 'nothing is lost' right after losing it."""
    import json as _json

    from molechestra.state import State
    _old_state(tmp_path)
    data = _json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    data["stages"]["md-inputs"]["args"]["exclude_ligand"] = "not json"
    (tmp_path / "state.json").write_text(_json.dumps(data), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        st = State(tmp_path)
    assert "excluded_ligands" not in st.data["meta"]
    assert "nothing is lost" not in caplog.text.lower()
    assert "--exclude-ligand" in caplog.text        # it still has to be said


def test_f446_analyze_says_the_md_ran_with_that_ligand_free(tmp_path, caplog):
    """R3 of the review: the MD changed and `analyze` did not know. It is the
    safe direction of the loop - `analyze` INFORMS, it decides nothing about
    the MD - and it is where the MM/GBSA receptor gets quoted."""
    work = _system(tmp_path)
    _md_inputs(work, "--unrestrained-ligand", "ETH")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        caplog.clear()               # only what `analyze` itself says
        _two(work, "--analyze-ligand", "LIG")
    assert "unrestrained" in caplog.text.lower() and "ETH" in caplog.text
