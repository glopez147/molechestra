"""F292 - one Vina-GPU invocation per GPU at a time (file lock per device).

Measured on the GPU station (RTX 5080, 2026-11-23, F194): of k invocations of the
binary started together on one GPU exactly one survives; the others die with
CL_OUT_OF_HOST_MEMORY. The F194 retry with a fixed pause re-synchronised the
ones that collided. The fix serialises the invocations with an exclusive
flock() on one file per GPU, seen by the molechestra processes of every user.

The real-concurrency tests need fcntl (Linux/macOS): they are skipped on
Windows, where there is no Vina-GPU binary to protect.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import time

import pytest
from gpu_dock_helpers import CL_HOST_MEMORY_ERROR, OUTPUT, fake_binary, fake_ligand, gpu_dp

from molechestra import dockengines
from molechestra.errors import PreflightError

fcntl = pytest.importorskip("fcntl", reason="flock() needs fcntl (POSIX)")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv(dockengines.GPU_LOCK_DIR_ENV, str(tmp_path / "locks"))
    monkeypatch.delenv(dockengines.GPU_LOCK_TIMEOUT_ENV, raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(dockengines, "GPU_RETRY_PAUSE", 0.0)
    monkeypatch.setattr(dockengines, "GPU_LOCK_POLL", 0.02)
    monkeypatch.setattr(dockengines, "LAST_GPU_ATTEMPTS", 1)


# --------------------------------------------------------------------------- #
# Which file, which GPU                                                        #
# --------------------------------------------------------------------------- #
def test_f292_the_lock_is_per_gpu_and_follows_cuda_visible_devices(
        monkeypatch, tmp_path):
    assert dockengines.gpu_lock_path().name == "molechestra-vinagpu-gpu0.lock"
    # the binary takes the FIRST visible device: that is the card to lock
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert dockengines.gpu_lock_path().name == "molechestra-vinagpu-gpu1.lock"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-3f2a/../x")
    name = dockengines.gpu_lock_path().name
    assert "/" not in name and name.startswith("molechestra-vinagpu-gpu")
    assert dockengines.gpu_lock_path().parent == tmp_path / "locks"


def test_f292_the_default_dir_is_shared_by_every_user(monkeypatch):
    """Not $XDG_RUNTIME_DIR or $TMPDIR: those are per user and two users on
    the same GPU would not see each other's lock."""
    monkeypatch.delenv(dockengines.GPU_LOCK_DIR_ENV)
    monkeypatch.setenv("TMPDIR", "/home/someone/tmp")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    assert str(dockengines.gpu_lock_path().parent) == "/tmp"


def test_f292_timeout_is_configurable_and_validated(monkeypatch):
    assert dockengines.gpu_lock_timeout() == dockengines.GPU_LOCK_TIMEOUT_DEFAULT
    monkeypatch.setenv(dockengines.GPU_LOCK_TIMEOUT_ENV, "12.5")
    assert dockengines.gpu_lock_timeout() == 12.5
    for bad in ("abc", "0", "-3"):
        monkeypatch.setenv(dockengines.GPU_LOCK_TIMEOUT_ENV, bad)
        with pytest.raises(PreflightError):
            dockengines.gpu_lock_timeout()


def test_f292_the_lock_file_is_usable_by_other_users(tmp_path):
    with dockengines.gpu_device_lock(path=tmp_path / "x.lock", timeout=5):
        pass
    mode = (tmp_path / "x.lock").stat().st_mode & 0o777
    assert mode == 0o666


def test_f292_an_existing_lock_file_is_opened_without_o_creat(tmp_path,
                                                              monkeypatch):
    """With fs.protected_regular an O_CREAT on another user's file in a
    sticky /tmp is refused: an existing file must be opened without it."""
    p = tmp_path / "x.lock"
    p.write_text("")
    flags = []
    real_open = os.open

    def spy(path, fl, *a):
        flags.append(fl)
        return real_open(path, fl, *a)

    monkeypatch.setattr(dockengines.os, "open", spy)
    with dockengines.gpu_device_lock(path=p, timeout=5):
        pass
    assert flags and not flags[0] & os.O_CREAT


# --------------------------------------------------------------------------- #
# Waiting, announcing, timing out                                              #
# --------------------------------------------------------------------------- #
def _hold(path, seconds, ready):
    fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    ready.set()
    time.sleep(seconds)
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)


def _holder(path, seconds):
    ctx = mp.get_context("fork")
    ready = ctx.Event()
    p = ctx.Process(target=_hold, args=(str(path), seconds, ready))
    p.start()
    assert ready.wait(10)
    return p


def test_f292_it_waits_for_the_turn_and_says_how_long(tmp_path, caplog):
    path = tmp_path / "x.lock"
    p = _holder(path, 0.6)
    try:
        with caplog.at_level(logging.INFO, logger="molechestra"):
            with dockengines.gpu_device_lock(path=path, timeout=30) as lk:
                pass
    finally:
        p.join(10)
    assert lk.waited >= 0.3
    said = "\n".join(r.getMessage() for r in caplog.records)
    assert "waiting for the turn" in said and "F292" in said
    assert "after waiting" in said


def test_f292_no_wait_no_message(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="molechestra"):
        with dockengines.gpu_device_lock(path=tmp_path / "x.lock",
                                         timeout=5) as lk:
            pass
    assert lk.waited < 0.3
    assert not [r for r in caplog.records if "F292" in r.getMessage()]


def test_f292_a_lock_held_forever_aborts_with_instructions(tmp_path):
    path = tmp_path / "x.lock"
    p = _holder(path, 3)
    try:
        with pytest.raises(PreflightError) as e:
            with dockengines.gpu_device_lock(path=path, timeout=0.3):
                pass
    finally:
        p.join(10)
    msg = str(e.value)
    assert "F292" in msg and str(path) in msg
    assert dockengines.GPU_LOCK_TIMEOUT_ENV in msg
    assert "fuser" in msg


def test_f292_the_lock_is_released_after_a_failure(tmp_path):
    path = tmp_path / "x.lock"
    with pytest.raises(RuntimeError):
        with dockengines.gpu_device_lock(path=path, timeout=5):
            raise RuntimeError("the binary failed")
    with dockengines.gpu_device_lock(path=path, timeout=0.2) as lk:
        assert lk.waited < 0.2


# --------------------------------------------------------------------------- #
# Inside dock_one_gpu                                                          #
# --------------------------------------------------------------------------- #
def test_f292_dock_one_gpu_holds_the_lock_while_the_binary_runs(
        tmp_path, monkeypatch):
    seen = []

    def fake_run_script(text, *, stage, work, name, tag=None, **kw):
        # the binary runs with the lock taken: a non-blocking try must fail
        fd = os.open(dockengines.gpu_lock_path(), os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append("free")
        except BlockingIOError:
            seen.append("held")
        finally:
            os.close(fd)
        out.write_text(OUTPUT)

    out = tmp_path / "dock_out.pdbqt"
    monkeypatch.setattr("molechestra.shell.run_script", fake_run_script)
    dockengines.dock_one_gpu("r", str(fake_ligand(tmp_path)), [0, 0, 0],
                             [20, 20, 20], gpu_dp(fake_binary(tmp_path)), 42,
                             out, tmp_path)
    assert seen == ["held"]
    # and it is free again afterwards
    with dockengines.gpu_device_lock(timeout=0.2) as lk:
        assert lk.waited < 0.2


def test_f292_the_f194_pause_happens_outside_the_lock(tmp_path, monkeypatch):
    """Between retries the GPU is released, so another run can use it."""
    calls = {"n": 0}
    state_during_pause = []

    def fake_run_script(text, *, stage, work, name, tag=None, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            from molechestra.errors import StageError
            raise StageError(CL_HOST_MEMORY_ERROR)
        out.write_text(OUTPUT)

    def spy_sleep(_s):
        fd = os.open(dockengines.gpu_lock_path(), os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            state_during_pause.append("free")
        except BlockingIOError:
            state_during_pause.append("held")
        finally:
            os.close(fd)

    out = tmp_path / "dock_out.pdbqt"
    monkeypatch.setattr("molechestra.shell.run_script", fake_run_script)
    monkeypatch.setattr(dockengines.time, "sleep", spy_sleep)
    dockengines.dock_one_gpu("r", str(fake_ligand(tmp_path)), [0, 0, 0],
                             [20, 20, 20], gpu_dp(fake_binary(tmp_path)), 42,
                             out, tmp_path)
    assert calls["n"] == 2
    assert state_during_pause == ["free"]


def _worker(lock_dir, log_path, i):
    os.environ[dockengines.GPU_LOCK_DIR_ENV] = lock_dir
    with dockengines.gpu_device_lock(timeout=30):
        with open(log_path, "a") as f:
            f.write(f"start {i} {time.monotonic():.6f}\n")
        time.sleep(0.2)
        with open(log_path, "a") as f:
            f.write(f"end {i} {time.monotonic():.6f}\n")


def test_f292_k_simultaneous_processes_never_overlap(tmp_path):
    """The property that F194 needs: with k processes started together, the
    critical sections never overlap (start/end strictly alternate)."""
    log = tmp_path / "order.txt"
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_worker,
                         args=(str(tmp_path / "locks"), str(log), i))
             for i in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
        assert p.exitcode == 0
    events = [ln.split() for ln in log.read_text().splitlines()]
    assert len(events) == 8
    kinds = [e[0] for e in events]
    assert kinds == ["start", "end"] * 4
    # each end belongs to the start right before it
    assert all(events[k][1] == events[k + 1][1] for k in range(0, 8, 2))
