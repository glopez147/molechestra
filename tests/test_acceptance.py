"""Acceptance suite (spec §13): reproduce the 4 reference systems.

The software is correct if, with the same inputs, it reproduces (within
tolerance) P53110, PRO3 (dimer) and DFR1: number of atoms, expected
DBC/NPH, charge 0, NaCl pairs, affinities ~±1-2 kcal/mol, salt concentration
149.9-151.6 mM. LYS9 is the exception: its input cofactor overlaps the
protein (F129), and what is expected is that molechestra REFUSES it, with rc=4 in
`assemble` and a message that blames the cofactor (`expect_abort`, F336).

CAREFUL with what "reproduces" means in each mode (see "TWO MODES" below). In
the default mode ('pinned'), PRO3 and DFR1 **are no longer compared against
the 2026-06 protocol** but against molechestra numbers measured on two machines;
the one that compares against the protocol is the 'auto' mode. And in
'pinned' no reference system exercises the productive-geometry criterion of
`placepose` (PROJECT §11), because the pose is pinned.

Requirements to run (if they are not met, the test is SKIPPED with a clear
reason):
  * conda env 'molechestra' active (gemmi, pdb2pqr, RDKit, Vina, Meeko, obabel,
    AmberTools + AMBERHOME) -> see preflight;
  * reference input structures in tests/data/<SYSTEM>/<structure>;
  * Ryde's published NADPH package (cofactors/published/, used with
    --cofactor nadph-ryde); the placeholders in cofactors/ are left alone.

Run only this suite:  pytest -s tests/test_acceptance.py
A single system:      pytest -s tests/test_acceptance.py -k P53110

TWO POSE MODES (F237). Vina CPU docking is not portable between machines, so
the pose `placepose` picks by distance -and with it the number of atoms-
changes from machine to machine:

  MOLECHESTRA_ACCEPTANCE_POSE=pinned   (DEFAULT) pins the pose with `--use-pose`.
      The number of atoms measures solvation, not the docking lottery. It is
      the portable mode; it does not exercise the productive-geometry
      criterion.
  MOLECHESTRA_ACCEPTANCE_POSE=auto     automatic criterion and the numbers of the
      2026-06 protocol. It exercises `placepose`, but its numbers hold per
      machine.

The details of the measurement behind each tolerance are in
reference_systems.py and in ANALISIS.md F237.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# direct import (not 'tests.reference_systems'): 'tests' is not a package and
# in some environments there is an installed 'tests' package that would shadow it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reference_systems import (
    AFFINITY_TOL,
    ATOM_TOL,
    ATOM_TOL_WATERS_PINNED,
    DEFAULT_ACCEPTANCE_FF,
    SALT_MAX_MM,
    SALT_MIN_MM,
    SYSTEMS,
)

from molechestra.paths import getenv

#: F237: 'pinned' (default) pins the pose with --use-pose; 'auto' uses the
#: automatic criterion and the protocol numbers. See the module docstring.
#: (The Spanish names of these constants and of modo_de_pose/spec_del_modo
#: are kept: test_f237_pinned_pose.py imports them.)
MODOS_POSE = ("pinned", "auto")
MODO_POR_DEFECTO = "pinned"


def modo_de_pose(environ=None) -> str:
    """The pose mode the environment asks for, normalised. Without the
    variable, the project default (F237)."""
    if environ is None:  # the real environment: the old MDPREP_* name too
        raw = getenv("MOLECHESTRA_ACCEPTANCE_POSE", MODO_POR_DEFECTO)
    else:
        raw = environ.get("MOLECHESTRA_ACCEPTANCE_POSE", MODO_POR_DEFECTO)
    return raw.strip().lower()


MODO_POSE = modo_de_pose()

DATA_DIR = Path(getenv("MOLECHESTRA_TEST_DATA") or ROOT / "tests" / "data")
COFDIR = ROOT / "molechestra" / "cofactors"
#: Ryde's published NADPH package (cofactors/published/index.json)
RYDE_PACKAGE = "nadph-ryde"

REQUIRED_BINS = ["gemmi", "pdb2pqr30", "obabel", "antechamber", "parmchk2",
                 "tleap", "parmed", "cpptraj", "mk_prepare_ligand.py"]


def _env_ready() -> str | None:
    """Return None if the environment is ready, or a reason to skip."""
    if not os.environ.get("CONDA_PREFIX"):
        return "no active conda env (CONDA_PREFIX)"
    missing = [b for b in REQUIRED_BINS if shutil.which(b) is None]
    if missing:
        return f"missing binaries: {missing}"
    try:
        import rdkit  # noqa: F401
        import vina  # noqa: F401
    except ImportError as e:
        return f"missing python module: {e.name}"
    if not os.environ.get("AMBERHOME") and not (
            Path(os.environ["CONDA_PREFIX"]) / "amber.sh").exists():
        return "AMBERHOME not set and no amber.sh (source amber.sh)"
    return None


def _ryde_params_ready() -> str | None:
    """Only for the systems that use Ryde's published parameters.

    They ship with molechestra in cofactors/published/ and are requested with
    '--cofactor nadph-ryde' (F127). cofactors/nadph.prep is still a
    placeholder on purpose (tleap aborts if it sees it, PROJECT §11): it is
    not looked at. Those carrying `auto_cofactor_params` need NONE of this:
    molechestra parameterises the cofactor from the chemical dictionary of the
    mmCIF itself."""
    from molechestra.paramcache import published_packages
    pkg = next((p for p in published_packages()
                if p.get("name") == RYDE_PACKAGE), None)
    if pkg is None:
        return f"published package '{RYDE_PACKAGE}' not found (cofactors/published/)"
    if not pkg.get("usable", True):
        return f"package '{RYDE_PACKAGE}' is marked not usable: {pkg.get('note')}"
    return None


def spec_del_modo(spec: dict, mode: str = MODO_POSE) -> dict:
    """The expectation that matches the pose mode (F237).

    In 'pinned', the system's `pinned` block overrides the protocol numbers
    and sets the atom tolerance measured between machines. A system without
    a `pinned` block (LYS9, the 5G6R ones) runs the same in both modes."""
    if mode not in MODOS_POSE:
        raise ValueError(
            f"MOLECHESTRA_ACCEPTANCE_POSE={mode!r}: only {' or '.join(MODOS_POSE)}")
    if mode == "auto":
        out = {k: v for k, v in spec.items() if k != "pinned"}
        # F237: with the automatic criterion the pose changes from machine to
        # machine. The tolerance is loosened ONLY where it was measured to be
        # needed (DFR1): loosening it across the board would be loosening
        # without evidence.
        if "atom_tol_waters_auto" in out:
            out["atom_tol_waters"] = out["atom_tol_waters_auto"]
        return out
    pinned = spec.get("pinned")
    if not pinned:
        return {k: v for k, v in spec.items() if k != "pinned"}
    out = {k: v for k, v in spec.items() if k != "pinned"}
    out.update(pinned)
    out["atom_tol_waters"] = ATOM_TOL_WATERS_PINNED
    return out


def _structure_path(sysname: str, spec: dict) -> Path:
    """The structure may ship with the repo (structure_dir) or come from tests/data/."""
    if spec.get("structure_dir"):
        return ROOT / spec["structure_dir"] / spec["structure"]
    return DATA_DIR / sysname / spec["structure"]


def _inputs_ready(sysname: str, spec: dict) -> str | None:
    struct = _structure_path(sysname, spec)
    if not struct.exists():
        return f"input structure missing: {struct}"
    if not spec.get("apo") and not spec.get("auto_cofactor_params"):
        reason = _ryde_params_ready()
        if reason:
            return reason
    if spec.get("center_on") == "pocket" and shutil.which("fpocket") is None:
        return "fpocket missing (cavities)"
    return None


def atoms_ok(observed: int, spec: dict) -> bool:
    """The number of atoms matches, or differs by at most `atom_tol_waters`
    WHOLE waters (a multiple of 3 TIP3P atoms). F128."""
    diff = observed - spec["atoms"]
    if "atom_tol_waters" not in spec:
        return abs(diff) <= ATOM_TOL
    return diff % 3 == 0 and abs(diff) <= 3 * spec["atom_tol_waters"]


def chosen_affinity(pose_table: dict) -> float | None:
    """The affinity of the pose placepose chose (F130)."""
    row = next(r for r in pose_table["rows"]
               if r["pose"] == pose_table["chosen_pose"])
    return row["affinity"]


def cmd_all(sysname: str, spec: dict, work: Path) -> list[str]:
    """The `molechestra all` command line for a system.

    `spec` is the one `spec_del_modo` returns: if it carries `use_pose`, the
    pose is pinned with --use-pose and the automatic criterion is out of play
    (F237)."""
    struct = _structure_path(sysname, spec)
    cmd = [
        sys.executable, "-m", "molechestra", "all",
        "-o", str(work),
        "--system-name", sysname,
        "--structure", str(struct),
        "--smiles", spec["smiles"],
        "--select-by", spec["select_by"],
        "--salt-mM", "150",
        # the ligand/cofactor force field cannot be left at the default:
        # these are measured numbers and the default may change (see the
        # comment on DEFAULT_ACCEPTANCE_FF in reference_systems.py)
        "--ff-ligand", spec.get("ff_ligand",
                                DEFAULT_ACCEPTANCE_FF["ff_ligand"]),
        "--charge-model", spec.get("charge_model",
                                   DEFAULT_ACCEPTANCE_FF["charge_model"]),
        # the reference numbers were measured with AM1-BCC; since 2026-09-28
        # the default is RESP (12 min of Psi4 per NADPH): the measured level
        # is pinned. End-to-end RESP was validated separately (PROJECT §5.19).
        "--am1bcc",
    ]
    if spec.get("apo"):
        cmd += ["--no-cofactor"]
        if spec.get("ignore_het"):
            cmd += ["--ignore-het"]
        if spec.get("center_on"):
            cmd += ["--center-on", spec["center_on"]]
        if spec.get("pockets"):
            cmd += ["--pockets", str(spec["pockets"])]
    else:
        cmd += ["--cofactor-resname", spec["cofactor_resname"],
                "--center-atom", spec["center_atom"],
                "--cof-reactive", spec["center_atom"],
                "--lig-reactive", str(spec["lig_reactive"])]
        if spec.get("cofactor_lib_resname"):
            cmd += ["--cofactor-lib-resname", spec["cofactor_lib_resname"]]
        if not spec.get("auto_cofactor_params"):
            # published parameters (Ryde): the path of the original protocol.
            # The package defines the NPH unit (charge -4) and ships nadph.map.
            cmd += ["--cofactor", RYDE_PACKAGE]
    if spec.get("his_override"):
        cmd += ["--his-override", spec["his_override"]]
    if spec.get("use_pose") is not None:
        cmd += ["--use-pose", str(spec["use_pose"])]
    return cmd


def logged_errors(work: Path) -> str:
    """The ERROR records of every molechestra log of the work dir
    (<work>/logs/molechestra_*.log, the DEBUG file log), joined, with their
    continuation lines. cli.py logs the abort message there whole; the console
    is not captured, so the run keeps streaming with -s."""
    out = []
    for log in sorted((work / "logs").glob("molechestra_*.log")):
        keep = False
        for line in log.read_text(encoding="utf-8",
                                  errors="replace").splitlines():
            # a record starts with 'HH:MM:SS LEVEL'; a line without that
            # prefix continues the previous record
            if line[:2].isdigit() and line[2:3] == ":":
                keep = line[9:14] == "ERROR"
            if keep:
                out.append(line)
    return "\n".join(out)


def check_expected_abort(sysname: str, expect: dict, rc: int,
                         work: Path) -> None:
    """F336: a reference system whose CORRECT outcome is that molechestra refuses
    it (LYS9, F129). It demands the exact exit code, the stage it stopped at
    (the earlier stages 'done' in state.json, that one not) and stable
    fragments of the message, not the whole sentence."""
    stage = expect["stage"]
    assert rc == expect["rc"], \
        (f"[{sysname}] molechestra had to abort with rc={expect['rc']} in "
         f"'{stage}' and returned rc={rc}")
    from molechestra import STAGES
    stages = json.loads((work / "state.json").read_text())["stages"]
    not_done = [s for s in STAGES[:STAGES.index(stage)]
                if stages.get(s, {}).get("status") != "done"]
    assert not not_done, \
        f"[{sysname}] it stopped before '{stage}': not done {not_done}"
    assert stages.get(stage, {}).get("status") != "done", \
        f"[{sysname}] '{stage}' finished and it had to abort there"
    msg = logged_errors(work)
    for frag in expect.get("message", []):
        assert frag in msg, \
            f"[{sysname}] the abort message lacks {frag!r}:\n{msg}"
    for frag in expect.get("not_in_message", []):
        assert frag not in msg, \
            f"[{sysname}] the abort message must not say {frag!r}:\n{msg}"


def run_all(sysname: str, spec: dict, work: Path) -> dict:
    cmd = cmd_all(sysname, spec, work)
    print("\n$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if spec.get("expect_abort"):
        # F336: the abort is the expected outcome (LYS9, F129)
        check_expected_abort(sysname, spec["expect_abort"], proc.returncode,
                             work)
        return {}
    assert proc.returncode == 0, f"molechestra all failed for {sysname} (rc={proc.returncode})"

    validation = json.loads((work / "validation.json").read_text())
    energies = json.loads((work / "dock_energies.json").read_text())
    pose = json.loads((work / "pose_table.json").read_text())
    return {"validation": validation, "energies": energies, "pose": pose}


@pytest.mark.parametrize("sysname", list(SYSTEMS.keys()))
def test_reference_system(sysname, tmp_path):
    spec = spec_del_modo(SYSTEMS[sysname])
    print(f"\n[{sysname}] pose mode: {MODO_POSE}"
          + (f" (--use-pose {spec['use_pose']})" if spec.get("use_pose")
             else " (automatic criterion)"))
    reason = _env_ready()
    if reason:
        pytest.skip(f"[{sysname}] environment not ready: {reason}")
    reason = _inputs_ready(sysname, spec)
    if reason:
        pytest.skip(f"[{sysname}] inputs not ready: {reason}")

    res = run_all(sysname, spec, tmp_path)
    if spec.get("expect_abort"):
        # F336: the abort was demanded inside run_all; there is no prepared
        # system to compare (LYS9, F129)
        return
    v = res["validation"]

    # --- net charge 0 ---
    assert abs(v["net_charge"]) < 1e-3, f"[{sysname}] charge != 0: {v['net_charge']}"

    # --- NATOM prmtop == inpcrd ---
    assert v["natom_prmtop"] == v["natom_inpcrd"]

    # --- expected number of atoms ---
    assert atoms_ok(v["natom_prmtop"], spec), \
        (f"[{sysname}] atoms {v['natom_prmtop']} != {spec['atoms']} "
         f"(tolerance: {spec.get('atom_tol_waters', 0)} waters)")

    # --- ligand and cofactor count ---
    counts = v["counts"]
    if spec.get("cof_copies"):
        assert counts.get(spec["cofactor_lib_resname"]) == spec["cof_copies"], \
            f"[{sysname}] cofactor copies: {counts}"
    assert v["expected_lig"] == spec["lig_copies"]

    # --- NaCl pairs ---
    assert counts["Cl-"] == spec["nacl_pairs"], \
        f"[{sysname}] NaCl {counts['Cl-']} != {spec['nacl_pairs']}"

    # --- salt concentration 149.9-151.6 mM ---
    # the band is the protocol's unless the system declares its own: the
    # rounding of N=round(salt*waters/55500) shows more in large boxes
    smin = spec.get("salt_min_mM", SALT_MIN_MM)
    smax = spec.get("salt_max_mM", SALT_MAX_MM)
    assert smin <= v["salt_conc_mM"] <= smax, \
        f"[{sysname}] salt {v['salt_conc_mM']} outside [{smin},{smax}]"

    # --- docking affinity (if there is a reference) ---
    if "best_affinity" in spec:
        best = min(res["energies"]["affinities"])
        assert abs(best - spec["best_affinity"]) <= AFFINITY_TOL, \
            f"[{sysname}] affinity {best} vs {spec['best_affinity']} ±{AFFINITY_TOL}"
    # the CHOSEN pose is compared with the protocol's chosen one, not with the
    # best (in 'pinned' mode the chosen one is the one --use-pose pins: F237)
    if "chosen_affinity" in spec:
        chosen = chosen_affinity(res["pose"])
        assert chosen is not None, f"[{sysname}] the chosen pose has no affinity"
        assert abs(chosen - spec["chosen_affinity"]) <= AFFINITY_TOL, \
            (f"[{sysname}] affinity of the chosen pose {chosen} vs "
             f"{spec['chosen_affinity']} ±{AFFINITY_TOL}")

    # --- reactive distance of the chosen pose. In 'auto' it is the productive
    # geometry (that criterion picked the pose); in 'pinned' it is a MEASURED
    # property of the pinned pose, and need not be productive (F237).
    if "reactive_distance" in spec:
        row = next(r for r in res["pose"]["rows"]
                   if r["pose"] == res["pose"]["chosen_pose"])
        assert row["dist_reactive"] is not None, \
            f"[{sysname}] the pose was chosen without a productive distance"
        assert abs(row["dist_reactive"] - spec["reactive_distance"]) <= 1.0, \
            (f"[{sysname}] reactive distance {row['dist_reactive']:.2f} vs "
             f"{spec['reactive_distance']} +/- 1.0 A")

    # --- F19: ALL poses were evaluated, not just the first ---
    assert len(res["pose"]["rows"]) == len(res["energies"]["affinities"]), \
        (f"[{sysname}] {len(res['pose']['rows'])} poses evaluated out of "
         f"{len(res['energies']['affinities'])}: the F19 failure is back")


# --------------------------------------------------------------------------- #
# F206: the background salt overlapping the crystallographic waters           #
# --------------------------------------------------------------------------- #
#: F206 test structure: the one that reproduced the failure (3BOB, CDCA1 from
#: Thalassiosira weissflogii, native Cd). It is not in the repo: download it
#: from the PDB or point MOLECHESTRA_TEST_DATA at a folder that has it.
F206_SYS = "3BOB"
F206_ARGS = ["--chains", "A", "--center-on", "residues",
             "--center-residues", "A:263,A:315,A:325", "--no-cofactor",
             "--smiles", "Oc1ccccc1", "--dock-preset", "screen",
             "--keep-ions", "--keep-waters", "all", "--am1bcc"]


def test_f206_salt_does_not_overlap_a_water_with_crystallographic_waters(tmp_path):
    """With --keep-waters all, `addions` deletes the crystal waters that
    overlap a counterion and tleap does NOT renumber: the mol.N of the box
    waters ends up shifted. If molechestra uses the PDB position, `remove` deletes
    the previous residue and each salt ion stays on top of ITS water, at
    0.00 A (measured 2026-11-19: 43/44 in 3BOB, 69/70 in 1F9Z, 134/134 in
    1HZY).

    It needs real tleap: the defect is in the mapping PDB <-> tleap internal
    index, not in a pure function."""
    import math

    from molechestra import geometry

    reason = _env_ready()
    if reason:
        pytest.skip(f"[F206] environment not ready: {reason}")
    struct = DATA_DIR / F206_SYS / f"{F206_SYS}.cif"
    if not struct.exists():
        pytest.skip(f"[F206] structure missing: {struct}")

    cmd = [sys.executable, "-m", "molechestra", "all", "-o", str(tmp_path),
           "--system-name", F206_SYS, "--structure", str(struct),
           "--salt-mM", "150", "--to", "validate"] + F206_ARGS
    print("\n$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    assert proc.returncode == 0, f"[F206] molechestra all failed (rc={proc.returncode})"

    # the keys of salt_placement.json ("iones", "desfase_mol_n") are persisted
    # data written by s09_tleap: they stay as they are
    salt = json.loads((tmp_path / "salt_placement.json").read_text())
    assert salt["iones"], "[F206] the system came out without background salt: proves nothing"
    # the offset is real in this system (addions replaces crystal waters)
    assert salt["desfase_mol_n"] >= 1, \
        ("[F206] addions replaced no crystal water: the case that triggers "
         f"the failure was not reproduced (offset={salt['desfase_mol_n']})")
    ox = [(float(l[30:38]), float(l[38:46]), float(l[46:54]))
          for l in (tmp_path / "solv.pdb").read_text().splitlines()
          if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() == "WAT"
          and l[12:16].strip() in ("O", "OW")]
    worst = min(min(math.dist(e["xyz"], o) for o in ox) for e in salt["iones"])
    cutoff = geometry.OVERLAP_CUTOFF_HEAVY
    assert worst >= cutoff, \
        (f"[F206] the closest ion ended up {worst:.3f} A from a water O "
         f"(< {cutoff} A, validate's heavy-atom cutoff): the 'remove' of "
         f"pass 2 deleted another water")
    # and ONE water was deleted per ion, not one more: no other residue went
    n_p1 = sum(1 for l in (tmp_path / "solv_p1.pdb").read_text().splitlines()
               if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() == "WAT"
               and l[12:16].strip() in ("O", "OW"))
    assert n_p1 - len(ox) == len(salt["iones"]), \
        (f"[F206] from solv_p1 to solv {n_p1 - len(ox)} waters disappeared and "
         f"{len(salt['iones'])} ions were placed")
    v = json.loads((tmp_path / "validation.json").read_text())
    assert abs(v["net_charge"]) < 1e-3, f"[F206] charge != 0: {v['net_charge']}"
    assert SALT_MIN_MM <= v["salt_conc_mM"] <= SALT_MAX_MM, \
        f"[F206] salt {v['salt_conc_mM']} outside [{SALT_MIN_MM},{SALT_MAX_MM}]"
