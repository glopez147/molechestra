"""F194 - bounded retry of the Vina-GPU binary on CL_OUT_OF_HOST_MEMORY.

The binary dies with `Err-6:CL_OUT_OF_HOST_MEMORY` right after printing the
seed and BEFORE computing anything: no pdbqt is written. Because the run
carries a fixed seed, running the same command again is the SAME run, not
another sample. On the GPU station (RTX 5080, 2026-11-23) it was reproduced on demand
by starting several invocations at the same time on the same GPU, and the real
retry recovered with an output md5-identical to a clean run (ANALISIS.md, F194).

What these tests pin down:
  * only that exact error is retried, and only if nothing was written;
  * the retry is bounded, waits GPU_RETRY_PAUSE between attempts and is
    announced as a WARNING that names F194 (one per retry, none for the last);
  * any other failure, other OpenCL errors included, fails at the first
    attempt, as before;
  * a failure that DID leave an output is not retried (that is another bug).
"""

from __future__ import annotations

import logging
import shutil
import stat

import pytest
from gpu_dock_helpers import (
    CL_HOST_MEMORY_ERROR,
    OUTPUT,
    fake_binary,
    fake_ligand,
    gpu_dp,
    opencl_error,
)

from molechestra import dockengines
from molechestra.errors import PreflightError, StageError

_BOX = [20, 20, 20]


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    """The pause is real in production; in the tests it is 0 unless a test
    spies on it. LAST_GPU_ATTEMPTS is module state: restored after each test."""
    monkeypatch.setattr(dockengines, "GPU_RETRY_PAUSE", 0.0)
    monkeypatch.setattr(dockengines, "LAST_GPU_ATTEMPTS", 1)


class _Binary:
    """A `run_script` stand-in that fails with `errors[i]` on call i (None =
    write the pdbqt and succeed)."""

    def __init__(self, out, errors, write_on_failure=None):
        self.out, self.errors = out, list(errors)
        self.write_on_failure = write_on_failure
        self.calls, self.scripts = 0, []

    def __call__(self, text, *, stage, work, name, tag=None, **kw):
        self.calls += 1
        self.scripts.append(text)
        err = self.errors[self.calls - 1] if self.calls <= len(self.errors) \
            else None
        if err is None:
            self.out.write_text(OUTPUT)
            return
        if self.write_on_failure is not None:
            self.out.write_text(self.write_on_failure)
        raise StageError(err)


def _dock(tmp_path, monkeypatch, binary: _Binary):
    monkeypatch.setattr("molechestra.shell.run_script", binary)
    return dockengines.dock_one_gpu(
        "rec.pdbqt", str(fake_ligand(tmp_path)), [0, 0, 0], _BOX,
        gpu_dp(fake_binary(tmp_path)), 42, binary.out, tmp_path)


# --------------------------------------------------------------------------- #
# Which failure is retried                                                     #
# --------------------------------------------------------------------------- #
def test_f194_only_the_opencl_error_is_retryable():
    assert dockengines.gpu_failure_is_retryable(CL_HOST_MEMORY_ERROR)
    assert not dockengines.gpu_failure_is_retryable(
        "[dock] the external command failed with exit code 127.\n"
        "  error while loading shared libraries: libboost_system.so.1.77.0")
    assert not dockengines.gpu_failure_is_retryable(
        "No valid ligands in the input directory")
    assert not dockengines.gpu_failure_is_retryable("")


@pytest.mark.parametrize("code,name", [
    (-5, "CL_OUT_OF_RESOURCES"),
    (-4, "CL_MEM_OBJECT_ALLOCATION_FAILURE"),
])
def test_f194_other_opencl_errors_are_not_retried(tmp_path, monkeypatch,
                                                  code, name):
    """Other OpenCL errors in the exact format the binary prints them are real
    failures: they fail at the first attempt and do not name F194."""
    b = _Binary(tmp_path / "dock_out.pdbqt", [opencl_error(code, name)] * 3)
    with pytest.raises(StageError) as e:
        _dock(tmp_path, monkeypatch, b)
    assert b.calls == 1
    assert name in str(e.value)
    assert "F194" not in str(e.value)


# --------------------------------------------------------------------------- #
# The retry, with run_script replaced                                          #
# --------------------------------------------------------------------------- #
def test_f194_a_transient_opencl_failure_is_retried_and_the_dock_succeeds(
        tmp_path, monkeypatch, caplog):
    b = _Binary(tmp_path / "dock_out.pdbqt", [CL_HOST_MEMORY_ERROR])
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        aff = _dock(tmp_path, monkeypatch, b)
    assert aff == [-8.628]
    assert b.calls == 2
    assert dockengines.LAST_GPU_ATTEMPTS == 2
    # the retry is the SAME command: same seed, same box, byte for byte
    assert b.scripts[0] == b.scripts[1]
    assert "--seed 42" in b.scripts[1]
    said = "\n".join(r.getMessage() for r in caplog.records)
    assert "F194" in said
    assert "CL_OUT_OF_HOST_MEMORY" in said


def test_f194_it_can_recover_on_the_last_attempt(tmp_path, monkeypatch):
    n = dockengines.GPU_RETRY_ATTEMPTS
    b = _Binary(tmp_path / "dock_out.pdbqt", [CL_HOST_MEMORY_ERROR] * (n - 1))
    aff = _dock(tmp_path, monkeypatch, b)
    assert aff == [-8.628]
    assert b.calls == n
    assert dockengines.LAST_GPU_ATTEMPTS == n
    assert len(set(b.scripts)) == 1


def test_f194_a_zero_byte_output_counts_as_nothing_written(tmp_path,
                                                          monkeypatch):
    """An empty pdbqt next to the error is not a result: it is retried."""
    b = _Binary(tmp_path / "dock_out.pdbqt", [CL_HOST_MEMORY_ERROR],
                write_on_failure="")
    assert _dock(tmp_path, monkeypatch, b) == [-8.628]
    assert b.calls == 2


def test_f194_if_it_never_recovers_the_stage_still_fails(tmp_path, monkeypatch,
                                                         caplog):
    n = dockengines.GPU_RETRY_ATTEMPTS
    monkeypatch.setattr(dockengines, "GPU_RETRY_PAUSE", 0.25)
    sleeps = []
    monkeypatch.setattr(dockengines.time, "sleep", sleeps.append)
    b = _Binary(tmp_path / "dock_out.pdbqt", [CL_HOST_MEMORY_ERROR] * n)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        with pytest.raises(StageError) as e:
            _dock(tmp_path, monkeypatch, b)
    assert b.calls == n
    assert dockengines.LAST_GPU_ATTEMPTS == n
    # it waits between attempts, never after the last one
    assert sleeps == [0.25] * (n - 1)
    # one WARNING per retry, and none announces a wait after the last attempt
    retries = [r.getMessage() for r in caplog.records
               if "F194" in r.getMessage()]
    assert len(retries) == n - 1
    assert all(f"Attempt {i} of {n}" in m
               for i, m in enumerate(retries, 1))
    assert not any(f"Attempt {n} of {n}" in m for m in retries)
    msg = str(e.value)
    assert "F194" in msg
    assert "vina-cpu" in msg
    assert "dock_gpu_dock_out.sh" in msg


def test_f194_any_other_failure_is_not_retried(tmp_path, monkeypatch):
    """A missing library, a box over the limit, exit 127: those fail at the
    first attempt, exactly as before."""
    b = _Binary(tmp_path / "dock_out.pdbqt", [
        "[dock] the external command failed with exit code 127.\n"
        "  error while loading shared libraries"])
    with pytest.raises(StageError) as e:
        _dock(tmp_path, monkeypatch, b)
    assert b.calls == 1
    assert "F194" not in str(e.value)


def test_f194_a_failure_that_did_write_output_is_not_retried(tmp_path,
                                                             monkeypatch):
    """The retry is only legitimate because the binary died BEFORE computing.
    If there is already a pdbqt, something else happened and repeating the run
    would be hiding it."""
    b = _Binary(tmp_path / "dock_out.pdbqt", [CL_HOST_MEMORY_ERROR],
                write_on_failure=OUTPUT)
    with pytest.raises(StageError):
        _dock(tmp_path, monkeypatch, b)
    assert b.calls == 1


def test_f194_a_stale_pdbqt_is_cleared_before_every_attempt(tmp_path,
                                                            monkeypatch):
    """Leftovers from a previous run must not survive into the retry."""
    out = tmp_path / "dock_out.pdbqt"
    out.write_text("REMARK VINA RESULT:    -1.000      0.000      0.000\n")
    existed = []

    class _Watching(_Binary):
        def __call__(self, *a, **k):
            existed.append(self.out.exists())
            return super().__call__(*a, **k)

    aff = _dock(tmp_path, monkeypatch, _Watching(out, [CL_HOST_MEMORY_ERROR]))
    assert existed == [False, False]
    assert aff == [-8.628]


# --------------------------------------------------------------------------- #
# The attempt counter that s05_dock writes to the record (F291)                #
# --------------------------------------------------------------------------- #
def test_f194_a_successful_retry_is_counted_so_it_can_be_recorded(
        tmp_path, monkeypatch):
    """A retry that WORKED has to be written down too: with only the console
    WARNING, the record said the engine behaved and it had not."""
    _dock(tmp_path, monkeypatch,
          _Binary(tmp_path / "dock_out.pdbqt", [CL_HOST_MEMORY_ERROR]))
    assert dockengines.LAST_GPU_ATTEMPTS == 2


def test_f194_a_clean_run_after_a_retried_one_counts_one_attempt(
        tmp_path, monkeypatch):
    """The counter is not sticky: the next run starts again from scratch."""
    _dock(tmp_path, monkeypatch,
          _Binary(tmp_path / "dock_out.pdbqt", [CL_HOST_MEMORY_ERROR]))
    assert dockengines.LAST_GPU_ATTEMPTS == 2

    clean = _Binary(tmp_path / "dock_out.pdbqt", [])     # no error at all
    _dock(tmp_path, monkeypatch, clean)
    assert clean.calls == 1
    assert dockengines.LAST_GPU_ATTEMPTS == 1


def test_f194_a_check_that_fails_before_the_binary_counts_zero_attempts(
        tmp_path, monkeypatch):
    """If the run dies in a check BEFORE the binary is invoked (box over the
    compiled limit), the counter must not keep the value of the previous run:
    s05_dock would write somebody else's attempts into this run's record."""
    monkeypatch.setattr(dockengines, "LAST_GPU_ATTEMPTS", 3)
    b = _Binary(tmp_path / "dock_out.pdbqt", [])
    monkeypatch.setattr("molechestra.shell.run_script", b)
    with pytest.raises(PreflightError):
        dockengines.dock_one_gpu(
            "rec.pdbqt", str(fake_ligand(tmp_path)), [0, 0, 0], [40, 40, 40],
            gpu_dp(fake_binary(tmp_path)), 42, b.out, tmp_path)
    assert b.calls == 0
    assert dockengines.LAST_GPU_ATTEMPTS == 0


# --------------------------------------------------------------------------- #
# The same thing, but running a REAL fake binary through bash                  #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(shutil.which("bash") is None, reason="there is no bash")
def test_f194_end_to_end_with_a_binary_that_fails_once(tmp_path):
    """The whole path (run_script -> bash -> binary) with a binary that mimics
    the failure: the first invocation prints the seed and the OpenCL error and
    writes nothing; the second one writes the pdbqt."""
    d = tmp_path / "vinagpu"
    d.mkdir()
    for k in dockengines.GPU_KERNELS:
        (d / k).write_bytes(b"\x00kernel")
    counter = tmp_path / "attempts.txt"
    exe = d / dockengines.GPU_BIN
    exe.write_text(
        "#!/usr/bin/env bash\n"
        f"n=$(cat {counter.as_posix()} 2>/dev/null || echo 0)\n"
        f"echo $((n + 1)) > {counter.as_posix()}\n"
        'out=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "--out" ]; then out="$2"; fi\n'
        '  shift\n'
        'done\n'
        "echo 'Using random seed: 42'\n"
        'if [ "$n" = "0" ]; then echo "Err-6:CL_OUT_OF_HOST_MEMORY" >&2; '
        "exit 255; fi\n"
        'printf "MODEL 1\\nREMARK VINA RESULT:    -8.628      0.000'
        '      0.000\\nENDMDL\\n" > "$out"\n',
        encoding="utf-8", newline="\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)

    out = tmp_path / "dock_out.pdbqt"
    aff = dockengines.dock_one_gpu("rec.pdbqt", str(fake_ligand(tmp_path)),
                                   [0, 0, 0], _BOX, gpu_dp(exe), 42, out,
                                   tmp_path)
    assert aff == [-8.628]
    assert counter.read_text().strip() == "2"
    # the persisted script is still there, one per run name (it is what lets
    # the run be reproduced by hand)
    assert (tmp_path / "scripts" / "dock_gpu_dock_out.sh").is_file()
