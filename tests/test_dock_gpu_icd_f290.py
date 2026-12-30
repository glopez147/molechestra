"""F290 - Vina-GPU sees no OpenCL platform inside the conda env.

On the GPU station (RTX 5080, 2026-11-23) the binary ran fine from a plain shell and died with
`Err-1001:CL_PLATFORM_NOT_FOUND_KHR` when molechestra ran it inside the `molechestra`
env: the activate.d of ambertools-dac sets LD_LIBRARY_PATH=$CONDA_PREFIX/lib,
the binary loads conda's ocl-icd, and that loader only reads
$CONDA_PREFIX/etc/OpenCL/vendors, where the `ocl-icd-system` link to
/etc/OpenCL/vendors was missing. The stage failed with the generic hints (box,
kernels, stack, boost), none of which was the cause.

What is pinned: the error names F290 and the fix; it is NOT retried; and when
both F194 and F290 texts show up, F194 is the one reported.
"""

from __future__ import annotations

import logging

import pytest
from gpu_dock_helpers import (
    CL_HOST_MEMORY_ERROR,
    CL_NO_PLATFORM_ERROR,
    fake_binary,
    fake_ligand,
    gpu_dp,
)

from molechestra import dockengines
from molechestra.errors import StageError


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(dockengines, "GPU_RETRY_PAUSE", 0.0)
    monkeypatch.setattr(dockengines, "LAST_GPU_ATTEMPTS", 1)


def _fail_with(tmp_path, monkeypatch, text):
    """Run dock_one_gpu with a binary that always fails with `text`; return
    (number of invocations, the StageError message)."""
    calls = {"n": 0}

    def failing(script, *, stage, work, name, tag=None, **kw):
        calls["n"] += 1
        raise StageError(text)

    monkeypatch.setattr("molechestra.shell.run_script", failing)
    with pytest.raises(StageError) as e:
        dockengines.dock_one_gpu("r", str(fake_ligand(tmp_path)), [0, 0, 0],
                                 [20, 20, 20], gpu_dp(fake_binary(tmp_path)),
                                 42, tmp_path / "dock_out.pdbqt", tmp_path)
    return calls["n"], str(e.value)


def test_f290_no_platform_names_the_icd_and_is_not_retried(
        tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CONDA_PREFIX", "/opt/envs/mdprep")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        n, msg = _fail_with(tmp_path, monkeypatch, CL_NO_PLATFORM_ERROR)
    assert n == 1                                # a set-up error: no retry
    assert not dockengines.gpu_failure_is_retryable(CL_NO_PLATFORM_ERROR)
    assert "F290" in msg
    assert "/opt/envs/mdprep/etc/OpenCL/vendors" in msg
    assert "OCL_ICD_VENDORS=/etc/OpenCL/vendors" in msg
    assert "F194" not in msg
    assert not [r for r in caplog.records if "F194" in r.getMessage()]


def test_f290_without_conda_prefix_the_hint_still_says_where_to_look(
        tmp_path, monkeypatch):
    """Outside an activated env there is no CONDA_PREFIX: the hint names the
    variable instead of printing an empty path."""
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    _n, msg = _fail_with(tmp_path, monkeypatch, CL_NO_PLATFORM_ERROR)
    assert "F290" in msg
    assert "$CONDA_PREFIX/etc/OpenCL/vendors" in msg
    assert "None/etc" not in msg and " /etc/OpenCL/vendors/ocl-icd" not in msg


def test_f290_when_both_errors_appear_f194_wins(tmp_path, monkeypatch):
    """Both texts in the same output (e.g. a log that kept an earlier line):
    the retryable F194 error decides, so it is retried and reported as F194,
    with no F290 hint pointing somewhere else."""
    both = CL_NO_PLATFORM_ERROR + "    Err-6:CL_OUT_OF_HOST_MEMORY\n"
    assert dockengines.gpu_failure_is_retryable(both)
    n, msg = _fail_with(tmp_path, monkeypatch, both)
    assert n == dockengines.GPU_RETRY_ATTEMPTS
    assert "F194" in msg
    assert "F290" not in msg


def test_f290_the_fixture_is_the_text_seen_on_the_gpu_station():
    """Guard on the fixture itself: the error line is the one checkErr of the
    binary prints (OpenCL/src/wrapcl.cpp), and the F194 one is distinct."""
    assert "Err-1001:CL_PLATFORM_NOT_FOUND_KHR" in CL_NO_PLATFORM_ERROR
    assert dockengines.GPU_NO_PLATFORM_ERROR in CL_NO_PLATFORM_ERROR
    assert dockengines.GPU_NO_PLATFORM_ERROR not in CL_HOST_MEMORY_ERROR
