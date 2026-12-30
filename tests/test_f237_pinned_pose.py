"""F237: the acceptance suite pins the pose by default.

Vina CPU docking is not portable between machines (same binary, same inputs,
same seed), so the pose `placepose` picks by distance changes from machine to
machine and with it the number of atoms of the solvated system. By default the
suite runs with the PINNED pose (`--use-pose`) and keeps the automatic
criterion as an optional mode (`MOLECHESTRA_ACCEPTANCE_POSE=auto`).

These tests do not run the pipeline: they check the suite configuration, which
is what can be verified without AmberTools.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference_systems as rs  # noqa: E402
import test_acceptance as ta  # noqa: E402

#: the ones the IRED protocol measures that reach tleap. LYS9 is left out on
#: purpose: it aborts in `assemble` because of the input cofactor (F129).
IRED_WITH_PINNED_POSE = ("P53110", "PRO3", "DFR1")


def test_the_default_mode_is_pinned():
    """Without the environment variable, 'pinned'. It is tested against a FAKE
    environment: comparing against os.environ would be a tautology."""
    assert ta.modo_de_pose({}) == "pinned"
    assert ta.MODO_POR_DEFECTO == "pinned"
    assert ta.MODO_POSE in ta.MODOS_POSE


def test_the_mode_is_normalised():
    """Upper case and spaces must not change the mode."""
    assert ta.modo_de_pose({"MOLECHESTRA_ACCEPTANCE_POSE": "  AUTO "}) == "auto"
    assert ta.modo_de_pose({"MOLECHESTRA_ACCEPTANCE_POSE": "Pinned"}) == "pinned"


@pytest.mark.parametrize("sysname", IRED_WITH_PINNED_POSE)
def test_the_ired_systems_pin_the_pose(sysname):
    spec = rs.SYSTEMS[sysname]
    assert "pinned" in spec, f"{sysname} has to declare its 'pinned' block"
    assert spec["pinned"]["use_pose"] >= 1
    # and the pinned-mode numbers are its own, not the protocol's
    assert "atoms" in spec["pinned"]


@pytest.mark.parametrize("sysname", IRED_WITH_PINNED_POSE)
def test_the_command_line_has_use_pose_in_pinned(sysname, tmp_path):
    spec = ta.spec_del_modo(rs.SYSTEMS[sysname], "pinned")
    cmd = ta.cmd_all(sysname, spec, tmp_path)
    assert "--use-pose" in cmd, cmd
    assert cmd[cmd.index("--use-pose") + 1] == str(spec["use_pose"])


@pytest.mark.parametrize("sysname", IRED_WITH_PINNED_POSE)
def test_the_command_line_has_no_use_pose_in_auto(sysname, tmp_path):
    spec = ta.spec_del_modo(rs.SYSTEMS[sysname], "auto")
    cmd = ta.cmd_all(sysname, spec, tmp_path)
    assert "--use-pose" not in cmd, cmd


@pytest.mark.parametrize("sysname", IRED_WITH_PINNED_POSE)
def test_pinned_uses_its_tolerance_measured_across_machines(sysname):
    spec = ta.spec_del_modo(rs.SYSTEMS[sysname], "pinned")
    assert spec["atom_tol_waters"] == rs.ATOM_TOL_WATERS_PINNED
    # the pinned pose tolerance is TIGHTER than the one that had to be
    # loosened for the automatic criterion: that is the point of pinning it
    assert rs.ATOM_TOL_WATERS_PINNED < rs.ATOM_TOL_WATERS_AUTO_DFR1


def test_auto_loosens_the_tolerance_ONLY_for_dfr1():
    """With the automatic criterion DFR1 differs by 14 waters from the protocol
    on the GPU station (RTX 5080): the 5 of F128 are no longer enough. But
    P53110 differs by 1 water on both machines, so loosening it too would
    be loosening without evidence (flagged by the scientific reviewer on
    2026-11-21)."""
    dfr1 = ta.spec_del_modo(rs.SYSTEMS["DFR1"], "auto")
    assert dfr1["atoms"] == 31023          # the protocol's number
    assert dfr1["atom_tol_waters"] == rs.ATOM_TOL_WATERS_AUTO_DFR1
    assert 31065 - 31023 <= 3 * dfr1["atom_tol_waters"]

    p53110 = ta.spec_del_modo(rs.SYSTEMS["P53110"], "auto")
    assert p53110["atom_tol_waters"] == rs.ATOM_TOL_WATERS_IRED
    assert "atom_tol_waters_auto" not in rs.SYSTEMS["P53110"]


def test_pinned_replaces_the_dfr1_numbers_with_the_measured_ones():
    spec = ta.spec_del_modo(rs.SYSTEMS["DFR1"], "pinned")
    assert spec["atoms"] == 30990          # GPU station and lab server, 2026-11-21
    assert spec["use_pose"] == 1


def test_lys9_has_no_pinned_block():
    """It aborts in `assemble` before tleap (F129): there are no numbers to measure."""
    assert "pinned" not in rs.SYSTEMS["LYS9"]
    for mode in ta.MODOS_POSE:
        cmd = ta.cmd_all("LYS9", ta.spec_del_modo(rs.SYSTEMS["LYS9"], mode),
                         Path("/tmp/x"))
        assert "--use-pose" not in cmd


def test_the_5g6r_systems_run_the_same_in_both_modes(tmp_path):
    """Their numbers were measured with the automatic criterion and do not
    depend on the machine (verified on 2026-11-21 on the GPU station): untouched."""
    for sysname in ("5G6R_holo", "5G6R_holo_gaff2", "5G6R_apo"):
        a = ta.cmd_all(sysname, ta.spec_del_modo(rs.SYSTEMS[sysname], "auto"),
                       tmp_path)
        p = ta.cmd_all(sysname, ta.spec_del_modo(rs.SYSTEMS[sysname], "pinned"),
                       tmp_path)
        assert a == p, sysname
        assert "--use-pose" not in p


def test_unknown_mode_fails_hard():
    with pytest.raises(ValueError, match="MOLECHESTRA_ACCEPTANCE_POSE"):
        ta.spec_del_modo(rs.SYSTEMS["DFR1"], "lo-que-sea")


# --------------------------------------------------------------------------- #
# What the F237 conclusion has to tell the USER, not just the suite           #
# --------------------------------------------------------------------------- #
def test_the_methods_text_does_not_promise_reproducibility_across_machines(
        tmp_path, monkeypatch):
    """`molechestra methods` wrote just 'and seed 42'. A paper reader understands
    'reproducible', and across machines it is not."""
    import json

    from molechestra.methods import Data, _text

    from test_f212_dock_seed import _run_dock

    work, _extra, _ = _run_dock(tmp_path, monkeypatch, seed=42)
    state_data = json.loads((work / "state.json").read_text(encoding="utf-8"))
    for lang, fragment in (("en", "same machine"), ("es", "misma")):
        text = " ".join(_text(Data(work, state_data, lang), lang)[0])
        assert "42" in text
        assert fragment in text, (lang, "the F237 caveat is not in the methods")


def test_the_environment_fingerprint_includes_libc():
    """It was the missing datum to tell apart the two suspects of the F237
    hypothesis (CPU vs the system libm). And it can never bring the run down:
    on Windows `platform.libc_ver()` raises OSError."""
    from molechestra import envinfo

    h = envinfo.fingerprint(Path(envinfo.__file__).resolve().parent)
    assert "libc" in h["sistema"]
    assert isinstance(h["sistema"]["libc"], str)
    assert h["sistema"]["libc"]          # 'desconocido' if it could not be read
