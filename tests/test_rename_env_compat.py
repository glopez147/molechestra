"""The rename mdprep -> Molechestra (2026-12-24) and the environment.

The environment variables were MDPREP_*. On a machine where they are still
exported, reading only MOLECHESTRA_* would send, e.g., the parameter cache IN
SILENCE to the default directory. `paths.getenv` accepts the old name with a
warning; these tests pin the three cases and the call sites that use it, plus
the short `mch` entry point.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from molechestra import paths

ROOT = Path(__file__).resolve().parents[1]

#: every MOLECHESTRA_* variable the package reads, with its old name
ALL_VARS = ("MOLECHESTRA_PARAMS_DIR", "MOLECHESTRA_HEARTBEAT",
            "MOLECHESTRA_RESP_PYTHON", "MOLECHESTRA_VINA_GPU",
            "MOLECHESTRA_GPU_LOCK_DIR", "MOLECHESTRA_GPU_LOCK_TIMEOUT")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """No stray MDPREP_*/MOLECHESTRA_* of the machine, and fresh warnings."""
    for name in ALL_VARS:
        for var in (name, *paths.legacy_env_names(name)):
            monkeypatch.delenv(var, raising=False)
    paths._ENV_WARNED.clear()
    yield
    paths._ENV_WARNED.clear()


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and r.name == "molechestra"]


def test_rename_env_old_name_alone_is_used_and_warns(monkeypatch, caplog):
    monkeypatch.setenv("MDPREP_PARAMS_DIR", "/old/lib")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert paths.getenv("MOLECHESTRA_PARAMS_DIR") == "/old/lib"
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert "MDPREP_PARAMS_DIR is deprecated" in msgs[0]
    assert "MOLECHESTRA_PARAMS_DIR" in msgs[0]


def test_rename_env_new_name_alone_is_silent(monkeypatch, caplog):
    monkeypatch.setenv("MOLECHESTRA_PARAMS_DIR", "/new/lib")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert paths.getenv("MOLECHESTRA_PARAMS_DIR") == "/new/lib"
    assert _warnings(caplog) == []


def test_rename_env_both_different_new_wins_and_warns(monkeypatch, caplog):
    monkeypatch.setenv("MOLECHESTRA_PARAMS_DIR", "/new/lib")
    monkeypatch.setenv("MDPREP_PARAMS_DIR", "/old/lib")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert paths.getenv("MOLECHESTRA_PARAMS_DIR") == "/new/lib"
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert "IGNORED" in msgs[0] and "MDPREP_PARAMS_DIR" in msgs[0]


def test_rename_env_both_equal_is_silent(monkeypatch, caplog):
    monkeypatch.setenv("MOLECHESTRA_PARAMS_DIR", "/same")
    monkeypatch.setenv("MDPREP_PARAMS_DIR", "/same")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert paths.getenv("MOLECHESTRA_PARAMS_DIR") == "/same"
    assert _warnings(caplog) == []


def test_rename_env_none_set_gives_default(caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert paths.getenv("MOLECHESTRA_PARAMS_DIR") is None
        assert paths.getenv("MOLECHESTRA_PARAMS_DIR", "x") == "x"
    assert _warnings(caplog) == []


def test_rename_env_warns_once_per_process(monkeypatch, caplog):
    monkeypatch.setenv("MDPREP_VINA_GPU", "/old/bin")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        for _ in range(3):
            assert paths.getenv("MOLECHESTRA_VINA_GPU") == "/old/bin"
    assert len(_warnings(caplog)) == 1


def test_rename_env_heartbeat_keeps_the_latido_alias(monkeypatch, caplog):
    """MDPREP_LATIDO (the Spanish name of the heartbeat) still works, after
    MDPREP_HEARTBEAT."""
    assert paths.legacy_env_names("MOLECHESTRA_HEARTBEAT") == (
        "MDPREP_HEARTBEAT", "MDPREP_LATIDO")
    monkeypatch.setenv("MDPREP_LATIDO", "30")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert paths.getenv("MOLECHESTRA_HEARTBEAT") == "30"
    assert "MDPREP_LATIDO is deprecated" in _warnings(caplog)[0]
    monkeypatch.setenv("MDPREP_HEARTBEAT", "45")
    assert paths.getenv("MOLECHESTRA_HEARTBEAT") == "45"


def test_rename_env_rejects_a_name_outside_the_prefix():
    with pytest.raises(ValueError):
        paths.getenv("CONDA_PREFIX")


def test_rename_env_params_dir_follows_the_old_name(monkeypatch, tmp_path):
    """The case that motivated it: the parameter cache must not move."""
    from molechestra.paramcache import ParamLibrary
    monkeypatch.setenv("MDPREP_PARAMS_DIR", str(tmp_path))
    assert ParamLibrary().root == tmp_path


def test_rename_env_gpu_lock_follows_the_old_names(monkeypatch, tmp_path):
    from molechestra import dockengines
    monkeypatch.setenv("MDPREP_GPU_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("MDPREP_GPU_LOCK_TIMEOUT", "12")
    assert dockengines.gpu_lock_path().parent == tmp_path
    assert dockengines.gpu_lock_timeout() == 12.0


def test_rename_env_vina_gpu_binary_follows_the_old_name(monkeypatch, tmp_path):
    from molechestra import dockengines, toolchain
    binary = tmp_path / dockengines.GPU_BIN
    binary.write_text("")
    monkeypatch.setenv("MDPREP_VINA_GPU", str(tmp_path))
    assert dockengines.find_gpu_binary() == binary.resolve()
    tool = next(t for t in toolchain.ALL_TOOLS if t.env_var == dockengines.GPU_ENV)
    assert tool._from_env() == str(binary)


def test_rename_env_resp_python_follows_the_old_name(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from molechestra import resp
    monkeypatch.setenv("MDPREP_RESP_PYTHON", str(tmp_path / "python"))
    cands = resp._candidates(SimpleNamespace(resp_python=None))
    assert cands[0] == tmp_path / "python"


def test_rename_env_no_direct_reads_of_molechestra_vars_left():
    """Every MOLECHESTRA_* read goes through paths.getenv (a direct
    os.environ read would ignore the old name in silence)."""
    pat = re.compile(r"os\.(environ\.get|getenv)\(\s*[\"']MOLECHESTRA_|"
                     r"os\.environ\[\s*[\"']MOLECHESTRA_")
    offenders = [f"{p.relative_to(ROOT)}:{i}"
                 for p in sorted((ROOT / "molechestra").rglob("*.py"))
                 for i, line in enumerate(p.read_text(encoding="utf-8")
                                          .splitlines(), 1)
                 if pat.search(line)]
    assert offenders == []


def test_rename_run_replicas_template_accepts_mdprep_root():
    tmpl = (ROOT / "molechestra" / "templates" /
            "run_replicas.sh.tmpl").read_text(encoding="utf-8")
    i_old = tmpl.index('MOLECHESTRA_ROOT="$MDPREP_ROOT"')
    i_default = tmpl.index('MOLECHESTRA_ROOT="${MOLECHESTRA_ROOT:-__MOLECHESTRA_ROOT__}"')
    assert i_old < i_default
    assert "MDPREP_ROOT is deprecated" in tmpl


def test_rename_mch_entry_point_is_declared():
    """`mch` is a short alias of `molechestra`: same target. Read without
    tomllib so that it also runs on Python 3.10."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[)", text,
                      re.S | re.M).group(1)
    scripts = dict(re.findall(r'^([\w-]+)\s*=\s*"([^"]+)"', block, re.M))
    assert scripts["molechestra"] == "molechestra.cli:main"
    assert scripts["mch"] == scripts["molechestra"]
