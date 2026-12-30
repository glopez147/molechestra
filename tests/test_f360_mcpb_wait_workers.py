"""F360: `mcpb._wait` waited for the Psi4 workers in series (`p.wait()` one by
one) and, at the first failure, raised StageError without terminating the
others. With the N gradient workers of `partial_hessian`, a grads1 that dies
after a minute was only reported when grads0 finished (hours), and after the
error the other Psi4 were still alive holding their cores. F361: `_launch`
opened the worker's .stdout and never closed it.

Without real QM: fake Popen with `poll()`/`wait()`/`terminate()`/`kill()`."""
import json
import subprocess
import time
from pathlib import Path

import pytest

from molechestra import mcpb
from molechestra.errors import StageError


class FakeProc:
    """A fake worker: it finishes with `rc` after `polls` calls to poll()
    (None = it never finishes on its own). It records terminate/kill."""

    def __init__(self, rc=0, polls=0, ignores_terminate=False):
        self.rc = rc
        self.polls_left = polls
        self.ignores_terminate = ignores_terminate
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.wait_calls = []

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        if self.polls_left is None:
            return None
        if self.polls_left <= 0:
            self.returncode = self.rc
            return self.returncode
        self.polls_left -= 1
        return None

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if self.returncode is not None:
            return self.returncode
        if self.polls_left is None:
            # it does not finish on its own: a wait without a timeout would
            # hang the test
            if timeout is None:
                raise AssertionError("wait() without a timeout on a worker "
                                     "that does not finish: _wait is still "
                                     "serial")
            raise subprocess.TimeoutExpired("psi4", timeout)
        self.returncode = self.rc
        return self.rc

    def terminate(self):
        self.terminated = True
        if not self.ignores_terminate:
            self.returncode = -15
            self.polls_left = 0

    def kill(self):
        self.killed = True
        self.returncode = -9
        self.polls_left = 0


def _job(tmp_path, name, *, ok, stdout="all fine\n"):
    job_file = tmp_path / f"{name}.json"
    job_file.write_text("{}")
    (tmp_path / f"{name}.stdout").write_text(stdout)
    if ok:
        (tmp_path / f"{name}_res.json").write_text(
            json.dumps({"nombre": name}), encoding="utf-8")
    return job_file


@pytest.fixture(autouse=True)
def _fast_poll(monkeypatch):
    monkeypatch.setattr(mcpb, "WAIT_POLL_SECONDS", 0.001, raising=False)
    monkeypatch.setattr(mcpb, "TERMINATE_GRACE_SECONDS", 0.01, raising=False)


def test_f360_wait_reports_the_failure_without_waiting_for_the_slow_one(tmp_path):
    """grads0 never finishes (hours of Psi4); grads1 dies straight away with an
    SCF that does not converge: the error has to come out now, with the F131
    diagnosis of grads1, without a blocking wait() on grads0."""
    slow = FakeProc(rc=0, polls=None)
    bad = FakeProc(rc=1, polls=2)
    jf0 = _job(tmp_path, "grads0", ok=False)
    jf1 = _job(tmp_path, "grads1", ok=False, stdout=(
        "Traceback...\npsi4.driver.p4util.exceptions.SCFConvergenceError: "
        "Could not converge SCF iterations in 200 iterations.\n"))
    t0 = time.monotonic()
    with pytest.raises(StageError) as e:
        mcpb._wait([(slow, jf0), (bad, jf1)])
    assert time.monotonic() - t0 < 5
    msg = str(e.value)
    assert "grads1.json" in msg and "rc=1" in msg
    assert "It was the SCF, which did not converge" in msg
    assert "grads1.psi4.out" in msg


def test_f360_wait_stops_the_other_workers_on_first_failure(tmp_path):
    """After the failure no Psi4 is left alive: terminate, and kill the one
    that does not answer within the grace period (the GPU station: a cap of 20
    cores)."""
    slow = FakeProc(rc=0, polls=None)
    stubborn = FakeProc(rc=0, polls=None, ignores_terminate=True)
    bad = FakeProc(rc=1, polls=1)
    jobs = [(slow, _job(tmp_path, "grads0", ok=False)),
            (stubborn, _job(tmp_path, "grads1", ok=False)),
            (bad, _job(tmp_path, "grads2", ok=False))]
    with pytest.raises(StageError, match="grads2.json"):
        mcpb._wait(jobs)
    assert slow.terminated and slow.returncode is not None
    assert stubborn.terminated and stubborn.killed
    assert stubborn.returncode is not None
    # the one that failed had already finished: it is not touched
    assert not bad.terminated and not bad.killed
    # the wait after terminate carries a timeout (it does not hang)
    assert all(t is not None for t in slow.wait_calls + stubborn.wait_calls)


def test_f360_wait_stops_the_workers_on_any_exception(tmp_path, monkeypatch):
    """A Ctrl-C (or any exception) during the wait does not leave orphan Psi4
    either."""
    slow = FakeProc(rc=0, polls=None)

    def boom(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(mcpb.time, "sleep", boom)
    with pytest.raises(KeyboardInterrupt):
        mcpb._wait([(slow, _job(tmp_path, "grads0", ok=False))])
    assert slow.terminated


def test_f360_wait_keeps_the_order_of_the_results(tmp_path):
    """The results come out in the order of `procs`, not in the order they
    arrive (partial_hessian and the `(r,) = _wait(...)` depend on that)."""
    late = FakeProc(rc=0, polls=5)
    early = FakeProc(rc=0, polls=0)
    out = mcpb._wait([(late, _job(tmp_path, "grads0", ok=True)),
                      (early, _job(tmp_path, "grads1", ok=True))])
    assert out == [{"nombre": "grads0"}, {"nombre": "grads1"}]
    assert not late.terminated and not early.terminated


def test_f360_wait_rc0_without_result_is_still_a_failure(tmp_path):
    """rc=0 without _res.json is still a failure (as before)."""
    other = FakeProc(rc=0, polls=None)
    with pytest.raises(StageError, match=r"grads0\.json, rc=0"):
        mcpb._wait([(FakeProc(rc=0, polls=0), _job(tmp_path, "grads0", ok=False)),
                    (other, _job(tmp_path, "grads1", ok=False))])
    assert other.terminated


def test_f361_launch_closes_its_log_handle(tmp_path, monkeypatch):
    """F361: the .stdout that `_launch` opened for the worker stayed open in
    the parent process (on Windows that blocks deleting the folder). The child
    has its own copy: the parent closes it as soon as it has launched."""
    from molechestra import resp
    monkeypatch.setattr(resp, "qm_environment", dict)
    seen = {}

    def fake_popen(cmd, stdout=None, **kw):
        seen["log"] = stdout
        assert not stdout.closed
        return FakeProc()
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    mcpb._launch(Path("py"), {"x": 1}, tmp_path / "opt", "opt")
    assert seen["log"].closed
    (tmp_path / "opt" / "opt.stdout").unlink()      # Windows: it is not held


def test_f361_launch_closes_its_log_handle_if_popen_fails(tmp_path, monkeypatch):
    from molechestra import resp
    monkeypatch.setattr(resp, "qm_environment", dict)
    seen = {}

    def fake_popen(cmd, stdout=None, **kw):
        seen["log"] = stdout
        raise OSError("no such python")
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(OSError):
        mcpb._launch(Path("py"), {"x": 1}, tmp_path / "opt", "opt")
    assert seen["log"].closed


def test_f360_partial_hessian_stops_the_launched_workers_if_a_launch_fails(
        tmp_path, monkeypatch):
    """If launching grads1 fails (OSError, disk full...), grads0 is already
    running: it must not be left orphaned holding its cores."""
    monkeypatch.setattr(mcpb, "scf_reference", lambda *a, **k: {
        "energia": -5.0, "orbitales": str(tmp_path / "o.npy")})
    launched = []

    def fake_launch(py, job, folder, name):
        if name == "grads1":
            raise OSError("no space left on device")
        p = FakeProc(rc=0, polls=None)
        launched.append(p)
        return p, Path(folder) / f"{name}.json"
    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    mod = {"simbolos": ["Fe", "N"], "xyz": [[0.0, 0, 0], [2.0, 0, 0]],
           "carga": 0, "mult": 6, "metodo": "b3lyp", "base": "6-31g*"}
    with pytest.raises(OSError):
        mcpb.partial_hessian(Path("py"), mod, [0], tmp_path, processes=2,
                             cores=3, memory="1 GB")
    assert len(launched) == 1 and launched[0].terminated
