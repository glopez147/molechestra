"""Configuration of the acceptance suite, without running the pipeline (F127).

The suite (test_acceptance.py) was ALWAYS skipped: it required
cofactors/nadph.prep not to be a placeholder, and that guard is deliberate
(PROJECT §11). Ryde's real parameters ship in cofactors/published/ and are
used with '--cofactor nadph-ryde'. These tests pin that path."""

import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_acceptance as ta  # noqa: E402
from reference_systems import SYSTEMS  # noqa: E402


def test_acceptance_not_skipped_because_of_the_placeholder_f127(tmp_path, monkeypatch):
    """With the structure present, the Ryde systems are not skipped because
    of nadph.prep (the placeholder stays there on purpose)."""
    assert "PLACEHOLDER" in (ta.COFDIR / "nadph.prep").read_text(errors="replace")
    monkeypatch.setattr(ta, "DATA_DIR", tmp_path)
    for sysname in ("P53110", "PRO3", "LYS9", "DFR1"):
        spec = SYSTEMS[sysname]
        d = tmp_path / sysname
        d.mkdir()
        (d / spec["structure"]).write_text("dummy")
        assert ta._inputs_ready(sysname, spec) is None, sysname


def test_acceptance_uses_the_published_package_f127(tmp_path, monkeypatch):
    """The 'molechestra all' command uses --cofactor nadph-ryde and not the loose
    files (placeholders) of cofactors/."""
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        raise RuntimeError("stop")

    monkeypatch.setattr(subprocess, "run", fake_run)
    spec = SYSTEMS["P53110"]
    try:
        ta.run_all("P53110", spec, tmp_path)
    except RuntimeError:
        pass
    cmd = seen["cmd"]
    i = cmd.index("--cofactor")
    assert cmd[i + 1] == "nadph-ryde"
    assert "--cofactor-prep" not in cmd
    assert "--cofactor-frcmod" not in cmd
    # the unit the package defines is the one counted in the prmtop
    assert spec["cofactor_lib_resname"] == "NPH"


# --- F128: the atom references are from the PRE-SALT prmtops --------------- #
# Evidence (amber_prep/ of the IRED project, counted on the prmtop):
#   system   old_noSalt/  with salt (retleap_salt_3sys.sh, 27-06)  pairs
#   P53110      87888          87592                              74
#   LYS9        81016          80748                              67
#   DFR1        31123          31023                              25
# addionsrand replaces 2 waters per pair => -4 atoms per pair:
#   87888 - 4*74 = 87592 ; 81016 - 4*67 = 80748 ; 31123 - 4*25 = 31023.
# That is: 'atoms' was taken from the system WITHOUT salt and 'nacl_pairs'
# from the system WITH salt, and the two cannot come from the same prmtop.
# PRO3 was built from scratch already with salt (89939), and that is why it
# is the only consistent one.
ATOMS_WITH_SALT = {"P53110": 87592, "LYS9": 80748, "DFR1": 31023, "PRO3": 89939}


def test_atoms_consistent_with_nacl_pairs_f128():
    for sysname, with_salt in ATOMS_WITH_SALT.items():
        spec = SYSTEMS[sysname]
        assert spec["atoms"] == with_salt, sysname


def test_atom_tolerance_in_whole_waters_f128():
    """What was measured on the lab server on 2026-11-13 passes (P53110 +1 water,
    DFR1 +5, PRO3 exact); what is not a whole number of waters, or exceeds
    5, does not."""
    p, d, pro3 = SYSTEMS["P53110"], SYSTEMS["DFR1"], SYSTEMS["PRO3"]
    assert ta.atoms_ok(87595, p)
    assert ta.atoms_ok(31038, d)
    assert ta.atoms_ok(89939, pro3)
    assert not ta.atoms_ok(89942, pro3)          # PRO3 stays exact
    assert not ta.atoms_ok(31023 + 18, d)        # 6 waters
    assert not ta.atoms_ok(31023 + 4, d)         # not a whole water (one NaCl pair)
    assert not ta.atoms_ok(87888, p)             # the pre-salt count no longer passes


def test_chosen_affinity_separate_from_the_best_f130():
    """PRO3: the best of the 20 (-6.385) and the one chosen by distance
    (-5.603) are different fields, and chosen_affinity reads the row of
    chosen_pose."""
    spec = SYSTEMS["PRO3"]
    assert spec["best_affinity"] == -6.39
    assert spec["chosen_affinity"] == -5.60
    table = {"chosen_pose": 2, "rows": [{"pose": 1, "affinity": -6.43},
                                        {"pose": 2, "affinity": -5.56}]}
    assert ta.chosen_affinity(table) == -5.56


# --- F336: LYS9's expected outcome is the abort (F129) ---------------------- #
def _lys9_abort_message(tmp_path) -> str:
    """The REAL message report_clashes raises for a clash of the cofactor
    alone (the LYS9 case: NPH adenine inside PHE79, the ligand untouched)."""
    import pytest

    from molechestra.context import Ctx
    from molechestra.errors import ValidationError
    from molechestra.paths import Paths
    from molechestra.s08_assemble import report_clashes
    from molechestra.state import State

    work = tmp_path / "clash"
    work.mkdir()
    pdb = work / "complex.pdb"
    rows = [("PHE", "A", 79, "CZ", "C", 0.0, 0.0, 0.0),
            ("NPH", "A", 901, "N6A", "N", 0.65, 0.0, 0.0),
            ("LIG", "A", 902, "C1", "C", 20.0, 0.0, 0.0)]
    pdb.write_text("\n".join(
        f"ATOM  {i:5d} {name:<4s} {rn:<3s} {ch}{res:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}"
        for i, (rn, ch, res, name, el, x, y, z) in enumerate(rows, start=1))
        + "\nEND\n", encoding="utf-8")

    class _Args:
        pass

    ctx = Ctx(args=_Args(), paths=Paths(work), state=State(work), work=work)
    with pytest.raises(ValidationError) as e:
        report_clashes(ctx, pdb, {"LIG", "NPH"}, lig_resname="LIG")
    return str(e.value), e.value.exit_code


def _fake_aborted_run(work: Path, message: str, done_until: str) -> None:
    """A work dir as `molechestra all` leaves it when it aborts: state.json with
    the stages done up to `done_until` (inclusive) and the error in the file
    log, written through the real setup_logging."""
    import json

    from molechestra import STAGES
    from molechestra.shell import LOG, setup_logging

    work.mkdir(parents=True, exist_ok=True)
    stages = {s: {"status": "done"}
              for s in STAGES[:STAGES.index(done_until) + 1]}
    (work / "state.json").write_text(json.dumps({"stages": stages}))
    prev_handlers, prev_level = list(LOG.handlers), LOG.level
    setup_logging(work, "all", quiet=True)
    try:
        LOG.info("assemble: something before")
        LOG.error("%s", message)
        LOG.error("(exit code 4; log: x)")
    finally:
        for h in list(LOG.handlers):
            h.close()
            LOG.removeHandler(h)
        for h in prev_handlers:
            LOG.addHandler(h)
        LOG.setLevel(prev_level)


def test_lys9_expects_the_cofactor_abort_f336(tmp_path):
    """LYS9 declares the abort as its expectation, and the fragments it
    demands are in the message molechestra really raises today: if someone
    rewords report_clashes, this fails on any machine, not only when the
    acceptance suite runs."""
    from molechestra import STAGES
    from molechestra.errors import ValidationError

    exp = SYSTEMS["LYS9"]["expect_abort"]
    assert exp["rc"] == ValidationError.exit_code == 4
    assert exp["stage"] == "assemble" and exp["stage"] in STAGES
    msg, code = _lys9_abort_message(tmp_path)
    assert code == exp["rc"]
    for frag in exp["message"]:
        assert frag in msg, frag
    for frag in exp["not_in_message"]:
        assert frag not in msg, frag
    # the others are still expected to reach a prepared system
    assert [s for s, sp in SYSTEMS.items() if sp.get("expect_abort")] == ["LYS9"]


def test_check_expected_abort_demands_rc_stage_and_message_f336(tmp_path):
    """check_expected_abort passes ONLY with the declared rc, stopped at the
    declared stage, and with the cofactor message in the log."""
    import pytest

    exp = SYSTEMS["LYS9"]["expect_abort"]
    msg, _ = _lys9_abort_message(tmp_path)

    ok = tmp_path / "ok"
    _fake_aborted_run(ok, msg, "placepose")
    ta.check_expected_abort("LYS9", exp, 4, ok)

    with pytest.raises(AssertionError, match="rc=0"):       # it did not abort
        ta.check_expected_abort("LYS9", exp, 0, ok)
    with pytest.raises(AssertionError, match="rc=3"):       # another failure
        ta.check_expected_abort("LYS9", exp, 3, ok)

    early = tmp_path / "early"                              # died in dock
    _fake_aborted_run(early, msg, "recprep")
    with pytest.raises(AssertionError, match="stopped before"):
        ta.check_expected_abort("LYS9", exp, 4, early)

    pose = tmp_path / "pose"                                # blames the pose
    _fake_aborted_run(pose, "[assemble] there are 3 pairs of heavy atoms "
                      "closer than 2.2 A: the pose is overlapping the rest "
                      "of the system. What to do: --use-pose N", "placepose")
    with pytest.raises(AssertionError, match="lacks"):
        ta.check_expected_abort("LYS9", exp, 4, pose)
