"""User restraints in md-inputs (--restraint / --restraints-file /
--restraint-stages), PROJECT.md §13.1 and §5.31.

What is protected:
  * that every mask is resolved against the REAL prmtop and selects exactly
    one atom; anything else (missing residue, ambiguous name, range, wrong
    atom) aborts and says what is there;
  * that no number is invented: r1..r4 and rk2/rk3 (or k) are all required,
    and the stages too (there is no default);
  * that the .in files of the chosen stages, and only those, carry
    nmropt=1 + `&wt type='END'` + `DISANG=`, in the right place (heat.in
    keeps its TEMP0 ramp);
  * F250: with restraints in production md.in goes with iwrap=0 (a wrapped
    restart can split the restrained atoms across periodic images and the
    &rst distance is not imaged);
  * that GaMD + restraints in production aborts, that `export` refuses to drop
    them, and that `methods` and state.json record them.

The fixture `restraints_peptide.prmtop` is a real tleap prmtop (ff14SB) of
ACE-SER-ALA-GLY-ALA-NME in vacuum (50 atoms; SER 2 OG = atom 14, ALA 3 CB =
atom 22, ALA 5 CB = atom 39).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from molechestra import restraints as R
from molechestra.errors import PreflightError

FIX = Path(__file__).parent / "fixtures" / "restraints_peptide.prmtop"
DIST = "dist :2@OG :5@CB r1=0 r2=3.0 r3=3.5 r4=8 k=10"


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _args(tmp_path, **extra):
    base = {"output": str(tmp_path), "prod_ns": 1.0, "replicas": 1,
            "ntpr": None, "ntwr": None, "ntwx": None, "ntwe": None,
            "ntwprt": None, "engine": "sander", "seeds": None,
            "no_clean": False, "dt": None, "thermostat": None,
            "gamma_ln": None, "barostat": None, "temp": None,
            "heat_ps": None, "eq_ps": None, "eq_stages": None,
            "salt_cation": None, "salt_anion": None, "chunk_ns": None,
            "slurm": False, "systems": None, "system_name": None,
            "restraint": None, "restraints_file": None,
            "restraint_stages": None, "gamd": False, "membrane": None,
            "hmr": False}
    base.update(extra)
    return argparse.Namespace(**base)


def _ctx(tmp_path, **extra):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    paths = Paths(tmp_path)
    shutil.copy(FIX, paths.prmtop)
    shutil.copy(FIX.with_suffix(".inpcrd"), paths.inpcrd)
    return Ctx(args=_args(tmp_path, **extra), paths=paths,
               state=State(tmp_path), work=tmp_path)


def _run(tmp_path, **extra):
    from molechestra.s11_mdinputs import md_inputs
    ctx = _ctx(tmp_path, **extra)
    md_inputs(ctx)
    return ctx


def _read(tmp_path, name):
    return (tmp_path / name).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Syntax and numbers                                                           #
# --------------------------------------------------------------------------- #
def test_spec_with_k_sets_both_walls():
    r = R.parse_spec(DIST)
    assert r["type"] == "dist" and r["masks"] == [":2@OG", ":5@CB"]
    assert (r["r1"], r["r2"], r["r3"], r["r4"]) == (0.0, 3.0, 3.5, 8.0)
    assert r["rk2"] == r["rk3"] == 10.0


@pytest.mark.parametrize("missing", ["r1=0 ", "r4=8 ", "k=10"])
def test_a_missing_number_aborts_and_says_which(missing):
    spec = DIST.replace(missing.strip(), "")
    with pytest.raises(PreflightError) as e:
        R.parse_spec(spec)
    assert "missing" in str(e.value) and "does not invent" in str(e.value)


@pytest.mark.parametrize("spec, msg", [
    ("dist :2@OG :5@CB r1=0 r2=4 r3=3.5 r4=8 k=10", "r1 <= r2 <= r3 <= r4"),
    ("dist :2@OG r1=0 r2=3 r3=3.5 r4=8 k=10", "takes 2 atom masks"),
    ("angle :2@OG :2@CB :2@CA r1=0 r2=100 r3=110 r4=200 k=10", "[0, 180]"),
    ("torsion :2@OG :2@CB :2@CA :2@N r1=-180 r2=0 r3=10 r4=180 k=5",
     "within 180 deg"),
    ("dist :2@OG :5@CB r1=0 r2=3 r3=3.5 r4=8 k=10 rk2=3", "ambiguous"),
    ("dist :2@OG :5@CB r1=0 r2=3 r3=3.5 r4=8 k=0", "restrains nothing"),
    ("dist :2@OG :5@CB r1=0 r2=3 r3=3.5 r4=8 k=10 kk=1", "unknown key"),
    ("bend :2@OG :5@CB r1=0 r2=3 r3=3.5 r4=8 k=10", "unknown type"),
])
def test_invalid_numbers_abort(spec, msg):
    with pytest.raises(PreflightError) as e:
        R.parse_spec(spec)
    assert msg in str(e.value)


def test_stages_are_required_and_validated():
    with pytest.raises(PreflightError, match="no default"):
        R.requested(argparse.Namespace(restraint=[DIST], restraints_file=None,
                                       restraint_stages=None))
    with pytest.raises(PreflightError, match="no --restraint"):
        R.requested(argparse.Namespace(restraint=None, restraints_file=None,
                                       restraint_stages="eq"))
    with pytest.raises(PreflightError, match="comma list"):
        R.parse_stages("eq,production")
    assert R.parse_stages("prod, eq") == ("eq", "prod")
    assert R.parse_stages("all") == R.STAGES


def test_reentry_value_from_state_json_is_read_back():
    """state.json stores str(list): the re-entry (F46) must not turn it into
    one restraint called "['dist ...']"."""
    items, _ = R.requested(argparse.Namespace(
        restraint=str([DIST, DIST.replace(":5@CB", ":3@CB")]),
        restraints_file=None, restraint_stages="eq"))
    assert [i["masks"][1] for i in items] == [":5@CB", ":3@CB"]


def test_restraints_file_json_and_yaml(tmp_path):
    entry = {"type": "angle", "atoms": [":2@OG", ":2@CB", ":2@CA"],
             "r1": 80, "r2": 100, "r3": 120, "r4": 140, "rk2": 20, "rk3": 20,
             "label": "chi"}
    j = tmp_path / "r.json"
    j.write_text(json.dumps({"restraints": [entry]}), encoding="utf-8")
    assert R.read_file(j)[0]["label"] == "chi"
    yaml = pytest.importorskip("yaml")
    y = tmp_path / "r.yaml"
    y.write_text(yaml.safe_dump([entry]), encoding="utf-8")
    assert R.read_file(y)[0]["type"] == "angle"
    bad = tmp_path / "RST"
    bad.write_text(" &rst iat=1,2 &end\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="unsupported extension"):
        R.read_file(bad)


# --------------------------------------------------------------------------- #
# Masks against the real prmtop                                                #
# --------------------------------------------------------------------------- #
def test_masks_resolve_to_the_right_atoms():
    top = R.Topology(FIX)
    assert top.resolve(":2@OG", "t") == 13           # 0-based
    assert top.resolve(":SER@OG", "t") == 13
    assert top.resolve("@14", "t") == 13
    assert top.describe(13) == "SER 2 OG (atom 14)"
    out = R.resolve([R.parse_spec(DIST)], FIX)
    assert out[0]["iat"] == [14, 39]
    assert out[0]["atom_labels"] == ["SER 2 OG (atom 14)",
                                     "ALA 5 CB (atom 39)"]


@pytest.mark.parametrize("mask, msg", [
    (":ALA@CB", "matches 2 residues"),
    (":2@CD", "Its atoms: N H CA HA CB HB2 HB3 OG HG C O"),
    (":99@CA", "does not exist"),
    (":LIG@C1", "no residue named 'LIG'"),
    (":1-3@CA", "not a one-atom mask"),
    (":2@C*", "not a one-atom mask"),
    ("@51", "the prmtop has 50"),
    (":2", "not a one-atom mask"),
])
def test_a_mask_that_is_not_exactly_one_atom_aborts(mask, msg):
    with pytest.raises(PreflightError) as e:
        R.Topology(FIX).resolve(mask, "t")
    assert msg in str(e.value)


def test_the_same_atom_twice_aborts():
    with pytest.raises(PreflightError, match="same atom appears twice"):
        R.resolve([R.parse_spec(
            "dist :2@OG :SER@OG r1=0 r2=3 r3=3.5 r4=8 k=10")], FIX)


def test_without_prmtop_it_aborts(tmp_path):
    with pytest.raises(PreflightError, match="Run 'tleap' first"):
        R.resolve([R.parse_spec(DIST)], tmp_path / "SYS.prmtop")


# --------------------------------------------------------------------------- #
# The .in files                                                                #
# --------------------------------------------------------------------------- #
def test_only_the_chosen_stages_carry_the_restraints(tmp_path):
    _run(tmp_path, restraint=[DIST], restraint_stages="eq")
    for name in ("eq1.in", "eq5.in"):
        t = _read(tmp_path, name)
        assert "nmropt=1" in t and "nmropt=0" not in t
        assert "&wt type='END' &end\nDISANG=restraints.disang\n" in t
    for name in ("mini1.in", "md.in"):
        t = _read(tmp_path, name)
        assert "DISANG" not in t
    assert "DISANG" not in _read(tmp_path, "heat.in")
    assert "iwrap=1" in _read(tmp_path, "md.in")     # prod not restrained
    rst = _read(tmp_path, "restraints.disang")
    assert (" &rst iat=14,39, r1=0.0, r2=3.0, r3=3.5, r4=8.0, rk2=10.0, "
            "rk3=10.0, &end") in rst
    assert "SER 2 OG (atom 14) - ALA 5 CB (atom 39)" in rst


def test_heat_keeps_its_temperature_ramp(tmp_path):
    _run(tmp_path, restraint=[DIST], restraint_stages="heat")
    t = _read(tmp_path, "heat.in")
    assert t.count("nmropt=1") == 1
    assert t.count("type='TEMP0'") == 2
    # the redirection goes AFTER the END card, never before the &wt TEMP0
    assert t.index("type='END'") < t.index("DISANG=") \
        and t.index("type='TEMP0'") < t.index("type='END'")


def test_minimisation_block_goes_before_ewald(tmp_path):
    _run(tmp_path, restraint=[DIST], restraint_stages="min")
    t = _read(tmp_path, "mini2.in")
    assert "  nmropt=1,\n &end\n &wt type='END' &end\nDISANG=" in t
    assert t.index("DISANG=") < t.index("&ewald")


def test_f250_production_restraints_turn_iwrap_off(tmp_path):
    """F250: iwrap=1 wraps the restart; the next chunk starts with the pair
    possibly split across images and &rst distances are not imaged."""
    ctx = _run(tmp_path, restraint=[DIST], restraint_stages="eq,prod",
               chunk_ns=0.5)
    md = _read(tmp_path, "md.in")
    assert "iwrap=0" in md and "iwrap=1" not in md and "DISANG=" in md
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["iwrap"] == 0


def test_state_records_atoms_numbers_units_and_stages(tmp_path):
    ctx = _run(tmp_path, restraint=[DIST], restraint_stages="min,eq")
    st = ctx.state.data["stages"]["md-inputs"]
    r = st["extra"]["restraints"][0]
    assert r["iat"] == [14, 39] and r["masks"] == [":2@OG", ":5@CB"]
    assert r["units"] == {"r": "A", "rk": "kcal/(mol A^2)"}
    assert r["stages"] == ["min", "eq"]
    assert st["extra"]["restraint_stages"] == ["min", "eq"]
    assert "restraints.disang" in st["outputs"]
    from molechestra.state import stage_args
    recorded = stage_args("md-inputs", ctx.args)
    assert recorded["restraint_stages"] == "min,eq"
    # F243: a repeatable flag is stored as a JSON list, not as str(list): that
    # is what lets it come back from state.json as a list and not as the text
    # "['dist ...']" (which the next stage then could not read).
    import json as _json
    assert _json.loads(recorded["restraint"]) == [DIST]


def test_restraints_file_is_kept_in_the_work_dir(tmp_path):
    src = tmp_path / "elsewhere"
    src.mkdir()
    f = src / "my_restraints.json"
    f.write_text(json.dumps([{"type": "dist", "atoms": [":2@OG", ":3@CB"],
                              "r1": 0, "r2": 2.5, "r3": 4, "r4": 6,
                              "rk2": 5, "rk3": 5}]), encoding="utf-8")
    work = tmp_path / "w"
    work.mkdir()
    ctx = _run(work, restraints_file=str(f), restraint_stages="eq")
    assert (work / "restraints_input.json").is_file()
    assert "restraints_input.json" in ctx.state.data["stages"]["md-inputs"][
        "inputs"]
    assert "iat=14,22" in _read(work, "restraints.disang")


def test_without_restraints_nothing_changes_and_a_stale_file_goes(tmp_path):
    (tmp_path / "restraints.disang").write_text("old\n", encoding="utf-8")
    ctx = _run(tmp_path)
    assert not (tmp_path / "restraints.disang").exists()
    for name in ("mini1.in", "eq1.in", "md.in"):
        assert "DISANG" not in _read(tmp_path, name)
    assert "iwrap=1" in _read(tmp_path, "md.in")
    assert 'DISANG=""' in _read(tmp_path, "run_replicas.sh")
    assert ctx.state.data["stages"]["md-inputs"]["extra"]["restraints"] == []


def test_orchestrator_copies_the_disang_into_the_system_dir(tmp_path):
    _run(tmp_path, restraint=[DIST], restraint_stages="eq")
    sh = _read(tmp_path, "run_replicas.sh")
    assert 'DISANG="restraints.disang"' in sh
    assert 'cp "$IN_DIR/$DISANG" "$DISANG"' in sh


@pytest.mark.bash
def test_orchestrator_with_restraints_is_valid_bash(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("no bash")
    _run(tmp_path, restraint=[DIST], restraint_stages="eq")
    r = subprocess.run(["bash", "-n", str(tmp_path / "run_replicas.sh")],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


# --------------------------------------------------------------------------- #
# Compatibility                                                                #
# --------------------------------------------------------------------------- #
def test_gamd_with_production_restraints_aborts(tmp_path):
    with pytest.raises(PreflightError, match="GaMD"):
        _run(tmp_path, restraint=[DIST], restraint_stages="prod", gamd=True)


def test_hmr_and_membrane_are_compatible(tmp_path):
    """HMR changes masses and dt, ntp=3 the barostat: neither touches the
    &rst terms (internal coordinates)."""
    _run(tmp_path, restraint=[DIST], restraint_stages="eq,prod", hmr=True,
         membrane="POPC")
    eq = _read(tmp_path, "eq1.in")
    assert "ntp=3" in eq and "DISANG=" in eq and "dt=0.004" in eq


def test_export_refuses_to_drop_them(tmp_path):
    from molechestra.export import export
    ctx = _run(tmp_path, restraint=[DIST], restraint_stages="eq")
    (tmp_path / "SYS.inpcrd").write_text("x\n  50\n", encoding="utf-8")
    ctx.args.format = "openmm"
    ctx.args.export_dir = None
    ctx.args.prmtop = None
    ctx.args.inpcrd = None
    with pytest.raises(PreflightError, match="does not translate"):
        export(ctx)
    assert not (tmp_path / "openmm").exists()


@pytest.mark.parametrize("lang, text", [
    ("en", "user-defined restraint(s) were applied during equilibration"),
    ("es", "definidos por el usuario durante el equilibrado"),
])
def test_methods_report_them(tmp_path, lang, text):
    from molechestra.methods import _user_restraints_text
    ctx = _run(tmp_path, restraint=[DIST], restraint_stages="eq")
    e = ctx.state.data["stages"]["md-inputs"]["extra"]
    t = _user_restraints_text(e["restraints"], e["restraint_stages"],
                              lang == "es")
    assert text in t
    assert "SER 2 OG (atom 14)" in t and "kcal/(mol A^2)" in t
    assert "1/2" in t


# --------------------------------------------------------------------------- #
# Findings of the scientific review (F251-F254)                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec, msg", [
    # r3 == r4: in disnrg the tail beyond r4 has slope 2 rk3 (r4 - r3) = 0
    ("dist :2@OG :5@CB r1=0 r2=3 r3=3.5 r4=3.5 k=10", "NO upper wall"),
    ("dist :2@OG :5@CB r1=2 r2=2 r3=3.5 r4=6 k=10", "NO lower wall"),
    ("torsion :2@C :3@N :3@CA :3@C r1=-80 r2=-80 r3=-60 r4=-40 k=5",
     "NO lower wall"),
])
def test_f251_a_wall_of_zero_width_aborts(spec, msg):
    with pytest.raises(PreflightError, match=msg):
        R.parse_spec(spec)


def test_f251_a_lower_side_pinned_at_zero_is_fine():
    r = R.parse_spec("dist :2@OG :5@CB r1=0 r2=0 r3=3.5 r4=6 k=10")
    assert r["r1"] == r["r2"] == 0.0


def test_f253_torsion_walls_within_180_of_the_window_centre():
    """tornrg takes the torsion to +-180 deg of (r2+r3)/2: the window of the
    the GPU station test (r1=-180, r4=160 around -65) had an unreachable upper wall
    and an energy jump at 115 deg."""
    with pytest.raises(PreflightError, match="within 180 deg"):
        R.parse_spec("torsion :2@C :3@N :3@CA :3@C r1=-180 r2=-70 r3=-60 "
                     "r4=160 k=5")
    # a window that crosses +-180 is legitimate
    r = R.parse_spec("torsion :2@C :3@N :3@CA :3@C r1=100 r2=170 r3=190 "
                     "r4=260 k=5")
    assert r["r4"] == 260.0


@pytest.mark.parametrize("value", ["1,000", "inf", "nan"])
def test_f254_no_decimal_comma_and_no_inf(value):
    with pytest.raises(PreflightError, match="number"):
        R.parse_spec(f"dist :2@OG :5@CB r1=0 r2=3 r3=3.5 r4=8 k={value}")


def test_f254_atom_names_with_a_prime_are_read():
    r = R.parse_spec("dist :2@OG :FAD@C1' r1=0 r2=3 r3=3.5 r4=8 k=10")
    assert r["masks"] == [":2@OG", ":FAD@C1'"]


def test_initial_value_is_measured_and_matches_cpptraj(tmp_path, caplog):
    """cpptraj on the same inpcrd: d = 10.6267 A, angle N-CA-C(3) =
    111.1001 deg, torsion C(2)-N-CA-C(3) = -179.9998 deg."""
    ctx = _run(tmp_path, restraint=[
        DIST, "angle :3@N :3@CA :3@C r1=60 r2=100 r3=102 r4=150 k=20",
        "torsion :2@C :3@N :3@CA :3@C r1=-200 r2=-70 r3=-60 r4=100 k=5"],
        restraint_stages="eq")
    got = [r["initial"] for r in
           ctx.state.data["stages"]["md-inputs"]["extra"]["restraints"]]
    assert got == pytest.approx([10.6267, 111.1001, -179.9998], abs=2e-4)
    assert any("pull against each other" in m.getMessage()
               for m in caplog.records)


def test_torsion_sign_is_iupac():
    assert R.measure("torsion", [(1, 0, 0), (0, 0, 0), (0, 0, 1),
                                 (0, 1, 1)]) == pytest.approx(90.0)


def test_f252_orchestrator_carries_the_prmtop_hash(tmp_path):
    import hashlib
    ctx = _run(tmp_path, restraint=[DIST], restraint_stages="eq")
    sha = hashlib.sha256(ctx.paths.prmtop.read_bytes()).hexdigest()
    assert f'DISANG_PRMTOP_SHA="{sha}"' in _read(tmp_path, "run_replicas.sh")
    assert sha in _read(tmp_path, "restraints.disang")


@pytest.mark.bash
def test_f252_another_topology_is_refused_by_the_script(tmp_path):
    """`run --systems A B` runs ONE orchestrator over several folders: the
    .disang (atom numbers of A) must not be used with B's prmtop."""
    if not (shutil.which("bash") and shutil.which("sha256sum")):
        pytest.skip("no bash/sha256sum")
    _run(tmp_path, restraint=[DIST], restraint_stages="eq", engine="true",
         mini1_engine="same")
    other = tmp_path / "other"
    other.mkdir()
    (other / "B.prmtop").write_text("%FLAG TITLE\nother\n", encoding="utf-8")
    (other / "B.inpcrd").write_text("x\n 1\n", encoding="utf-8")
    r = subprocess.run(["bash", str(tmp_path / "run_replicas.sh"),
                        str(other)], capture_output=True, text=True,
                       check=False, cwd=tmp_path)
    assert r.returncode == 12, r.stdout + r.stderr
    assert "not the topology" in r.stderr
    assert not (other / "restraints.disang").exists()
