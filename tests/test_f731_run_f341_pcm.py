"""F731/F732: tools/fes_mcpb/run_f341_pcm.sh, the runner of the F341/F680 SCF
variants.

F731: `OUT=$(readlink -f "$2")` gives an empty string when the parent of OUT
does not exist, and the runner went on with OUT="" (the SCF wrote into the
cwd; the first launch of F680 (e) on the shared workstation was killed by hand for that).
F732: the runner printed `rc=137` for a variant killed by the OOM killer but
exited 0, so the chain of F680 (e) logged `step 2 ... rc=0`.

The runner is driven with stubs: a conda.sh that defines a no-op `conda`, a
"python" that exits with a chosen code, and a `resp` that writes its -t file.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tools" / "fes_mcpb" / "run_f341_pcm.sh"

pytestmark = pytest.mark.bash


def _exe(path: Path, text: str) -> Path:
    path.write_text(text, newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _posix(path: Path) -> str:
    """The path as the runner resolves it (`readlink -f`, as it does)."""
    return subprocess.run([shutil.which("bash"), "-c", 'readlink -f "$1"',
                           "_", str(path)], capture_output=True, text=True,
                          check=True).stdout.strip()


def _setup(tmp_path: Path, python_rc: int) -> tuple[dict, Path]:
    run = tmp_path / "run"
    run.mkdir()
    for f in ("resp1.in", "resp2.in", "SITE_large_mk.esp"):
        (run / f).write_text("x\n")
    (run / "resp2.chg").write_text("  0.1000000\n")
    code = tmp_path / "code"
    (code / "tools" / "fes_mcpb").mkdir(parents=True)
    (code / "tools" / "fes_mcpb" / "f341_pcm_esp.py").write_text("")
    stubs = tmp_path / "bin"
    stubs.mkdir()
    _exe(stubs / "fakepython", f"#!/usr/bin/env bash\nexit {python_rc}\n")
    # resp: copy the run's resp2.chg into the -t target (the control passes)
    _exe(stubs / "resp",
         "#!/usr/bin/env bash\nwhile [ $# -gt 0 ]; do\n"
         "  if [ \"$1\" = -t ]; then cp \"$RUN_CHG\" \"$2\"; fi; shift\n"
         "done\n")
    # mkdir: refuse anything outside tmp_path, so the bug of F731 (OUT="",
    # directories under /) cannot write outside the test
    real_mkdir = shutil.which("mkdir")
    _exe(stubs / "mkdir",
         "#!/usr/bin/env bash\nfor a in \"$@\"; do case \"$a\" in -*) ;; "
         f"\"$SAFE_ROOT\"*) ;; *) exit 1;; esac; done\nexec \"{real_mkdir}\" \"$@\"\n")
    conda_sh = tmp_path / "conda.sh"
    conda_sh.write_text("conda() { :; }\n", newline="\n")
    env = dict(os.environ,
               PATH=f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}",
               F341_PYTHON=str(stubs / "fakepython"),
               F341_CONDA_SH=str(conda_sh), F341_VARIANTS="v1",
               RUN_CHG=str(run / "resp2.chg"), SAFE_ROOT=_posix(tmp_path))
    return env, run


def _run(args, env, cwd):
    return subprocess.run([shutil.which("bash"), str(RUNNER), *args], env=env,
                          cwd=cwd, capture_output=True, text=True, timeout=60)


def test_run_f341_pcm_aborts_when_out_dir_cannot_be_resolved(tmp_path):
    env, run = _setup(tmp_path, python_rc=0)
    work = tmp_path / "cwd"
    work.mkdir()
    out = tmp_path / "missing_parent" / "out"
    p = _run([run.as_posix(), out.as_posix(), (tmp_path / "code").as_posix()], env, work)
    # either it made OUT (and wrote there) or it stopped: never the cwd
    assert not any(work.iterdir()), (p.stdout, p.stderr)
    if p.returncode == 0:
        assert (out / "orig" / "resp" / "resp2.chg").is_file()


def test_run_f341_pcm_exit_status_reports_a_failed_variant(tmp_path):
    env, run = _setup(tmp_path, python_rc=137)
    p = _run([run.as_posix(), (tmp_path / "out").as_posix(), (tmp_path / "code").as_posix()], env,
             tmp_path)
    assert "psi4 v1 rc=137" in p.stdout, p.stdout + p.stderr
    assert p.returncode != 0, p.stdout


def test_run_f341_pcm_exit_status_zero_when_all_pass(tmp_path):
    env, run = _setup(tmp_path, python_rc=0)
    p = _run([run.as_posix(), (tmp_path / "out").as_posix(), (tmp_path / "code").as_posix()], env,
             tmp_path)
    assert "control: resp2.chg reproduced byte for byte" in p.stdout, \
        p.stdout + p.stderr
    assert p.returncode == 0, p.stdout + p.stderr
