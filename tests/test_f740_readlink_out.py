"""F740: `readlink -f` prints NOTHING when the parent of the path does not
exist, and the long-running tools/ scripts went on with an empty path.

run_f341_pcm.sh did `OUT=$(readlink -f "$2")` and, with OUT="", the Psi4 step
wrote into the cwd and the RESP fit failed hours later (it killed a real launch
on the shared workstation). The same pattern was in f640_fixed_density_scan.sh (WORK) and in
tools/validation/freesolv/fe_molecule.sh (D, where `cd ""` is a silent no-op
and the windows were created in the cwd).

The QM/MD itself is not run: a stub stands in for the Python step and records
the arguments it got; conda is a no-op function.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PCM = ROOT / "tools" / "fes_mcpb" / "run_f341_pcm.sh"
SCAN = ROOT / "tools" / "fes_mcpb" / "f640_fixed_density_scan.sh"
FE = ROOT / "tools" / "validation" / "freesolv" / "fe_molecule.sh"

pytestmark = pytest.mark.bash


def _p(path: Path) -> str:
    return str(path).replace("\\", "/")


def _env(tmp_path: Path) -> tuple[dict, Path]:
    """Stub conda.sh + stub python that logs its arguments; fake HOME."""
    conda_sh = tmp_path / "conda.sh"
    conda_sh.write_text("conda() { :; }\n", newline="\n")
    log = tmp_path / "stub_calls.log"
    stub = tmp_path / "stub_python.sh"
    stub.write_text('printf "cwd=%s args=%s\\n" "$PWD" "$*" >> "$STUB_LOG"\n', newline="\n")
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ)
    env.update({
        "F341_CONDA_SH": _p(conda_sh),
        "F341_PYTHON": "bash " + _p(stub),
        "F341_VARIANTS": "gas",
        "STUB_LOG": _p(log),
        "HOME": _p(home),
    })
    return env, log


def _dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    run = tmp_path / "run"
    run.mkdir()
    code = tmp_path / "code"
    code.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    return run, code, cwd


def _bash(script: Path, args: list[str], env: dict, cwd: Path):
    return subprocess.run(["bash", _p(script), *args], env=env, cwd=cwd,
                          capture_output=True, text=True, timeout=60)


def test_run_f341_pcm_aborts_when_out_dir_cannot_be_resolved(tmp_path):
    """OUT under a path that cannot be created (a component is a regular
    file): the script must stop BEFORE the QM step, with a message that names
    the argument, instead of going on with OUT=""."""
    env, log = _env(tmp_path)
    run, code, cwd = _dirs(tmp_path)
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    r = _bash(PCM, [_p(run), _p(blocker / "out"), _p(code)], env, cwd)
    assert r.returncode != 0
    assert "OUT_DIR" in (r.stdout + r.stderr)
    assert not log.exists(), f"the QM step ran with an unresolved OUT: {log.read_text()}"
    assert list(cwd.iterdir()) == []


def test_run_f341_pcm_creates_missing_out_parent_instead_of_writing_to_cwd(tmp_path):
    """The case that killed the shared workstation launch: the PARENT of OUT_DIR did not
    exist. The output must land in OUT_DIR (created), never in the cwd."""
    env, log = _env(tmp_path)
    run, code, cwd = _dirs(tmp_path)
    out = tmp_path / "missing_parent" / "out"
    _bash(PCM, [_p(run), _p(out), _p(code)], env, cwd)
    assert out.is_dir()
    calls = log.read_text()
    assert f"{_p(out)} gas" in calls, calls


def test_run_f341_pcm_aborts_when_run_dir_does_not_exist(tmp_path):
    env, log = _env(tmp_path)
    _, code, cwd = _dirs(tmp_path)
    r = _bash(PCM, [_p(tmp_path / "nope" / "run"), _p(tmp_path / "out"), _p(code)], env, cwd)
    assert r.returncode != 0
    assert "RUN_DIR" in (r.stdout + r.stderr)
    assert not log.exists()


def test_f640_scan_creates_missing_work_parent(tmp_path):
    env, log = _env(tmp_path)
    run, code, cwd = _dirs(tmp_path)
    work = tmp_path / "missing_parent" / "work"
    _bash(SCAN, [_p(run), _p(work), _p(code)], env, cwd)
    assert work.is_dir()
    # $PWD may be spelled /tmp/... by Git Bash on Windows: compare the tail
    calls = log.read_text()
    assert "missing_parent/work args=" in calls, calls


def test_f640_scan_aborts_when_work_dir_cannot_be_resolved(tmp_path):
    env, log = _env(tmp_path)
    run, code, cwd = _dirs(tmp_path)
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    r = _bash(SCAN, [_p(run), _p(blocker / "work"), _p(code)], env, cwd)
    assert r.returncode != 0
    assert "WORK_DIR" in (r.stdout + r.stderr)
    assert not log.exists()


def test_fe_molecule_aborts_when_built_dir_does_not_exist(tmp_path):
    """`cd ""` succeeds in bash: with D="" the 20 lambda windows were created
    in the cwd."""
    env, _ = _env(tmp_path)
    _, _, cwd = _dirs(tmp_path)
    r = _bash(FE, [_p(tmp_path / "nope" / "built"), "10", "1"], env, cwd)
    assert r.returncode != 0
    assert "BUILT_DIR" in (r.stdout + r.stderr)
    assert list(cwd.iterdir()) == []
