"""Shared fixtures.

Charges default to RESP and `param` checks whether Psi4 is installed. On the
GPU station it is (env `molechestra-qm`): without this, a test of the library logic
would launch a real quantum calculation. By default the tests see a machine
WITHOUT Psi4; a test that needs the opposite overrides it with monkeypatch.
"""

import pytest


@pytest.fixture(autouse=True)
def _sin_psi4(monkeypatch):
    from molechestra import s06_param
    monkeypatch.setattr(s06_param, "resp_possible", lambda a: False)


@pytest.fixture(autouse=True)
def _no_opm_network(monkeypatch):
    """F749: the membrane report reads OPM's file and its API. No test goes
    to the network: one that wants an answer injects `urlopen`, and the
    default opener fails like a machine without network."""
    from molechestra import membrane_orient

    def blocked(url, timeout=None):
        import urllib.error
        raise urllib.error.URLError("network disabled in the tests")
    monkeypatch.setattr(membrane_orient, "_default_urlopen", blocked)


@pytest.fixture(autouse=True)
def _private_gpu_lock(monkeypatch, tmp_path_factory):
    """F292: the Vina-GPU lock lives in /tmp and is shared by every molechestra
    process of the machine. A test must never take (or wait for) the REAL one:
    on the GPU station a docking campaign could be holding it."""
    monkeypatch.setenv("MOLECHESTRA_GPU_LOCK_DIR",
                       str(tmp_path_factory.mktemp("gpu_lock")))


# --------------------------------------------------------------------------- #
# Tests that run bash (@pytest.mark.bash). On Windows, the bash.exe on PATH
# is usually the WSL launcher, which does not understand C:\... paths: those tests
# failed because of the environment, not the code (09-10-2026). They are skipped with a clear reason.
# --------------------------------------------------------------------------- #
def _has_posix_bash() -> bool:
    import shutil
    import sys
    bash = shutil.which("bash")
    if bash is None:
        return False
    if sys.platform == "win32":
        b = bash.lower()
        return not ("windowsapps" in b or "system32" in b)
    return True


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "bash: runs scripts with bash; skipped if there is no POSIX bash that understands OS paths")


def pytest_collection_modifyitems(config, items):
    if _has_posix_bash():
        return
    skip_marker = pytest.mark.skip(reason="no POSIX bash (on Windows, bash.exe is WSL and does not understand C:\\ paths)")
    for item in items:
        if "bash" in item.keywords:
            item.add_marker(skip_marker)


def pytest_addoption(parser):
    """--golden regenerates the characterisation fixtures (F390: the methods
    text) instead of comparing against them. It is run on purpose, in the same
    commit as the deliberate change, and the diff is reviewed."""
    parser.addoption("--golden", action="store_true", default=False,
                     help="regenerate the golden fixtures instead of checking "
                          "them")
