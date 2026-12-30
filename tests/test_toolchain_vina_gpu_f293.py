"""F293 - `molechestra doctor` said "AutoDock-Vina-GPU 2.1 not installed" for a
binary configured through $MOLECHESTRA_VINA_GPU, which the dock stage DOES find.

Seen on the GPU station (RTX 5080, 2026-11-23): in the same doctor report the toolchain table
said "[opt] AutoDock-Vina-GPU 2.1 not installed (optional)" and two lines below
the F290 check said "[ok] ... sees 1 OpenCL platform". The table only looked
in the PATH; `dockengines.find_gpu_binary` looks at $MOLECHESTRA_VINA_GPU first
(and the MANUAL tells users to set exactly that).
"""

from __future__ import annotations

from molechestra import dockengines, toolchain


def _vina_gpu_tool():
    (tool,) = [t for t in toolchain.ALL_TOOLS if t.key == "vina_gpu"]
    return tool


def test_f293_a_binary_given_by_the_env_var_is_found(tmp_path, monkeypatch):
    exe = tmp_path / dockengines.GPU_BIN
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setenv(dockengines.GPU_ENV, str(exe))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    tool = _vina_gpu_tool()
    assert tool.found()
    assert tool.location() == str(exe)


def test_f293_the_env_var_may_name_the_folder(tmp_path, monkeypatch):
    """find_gpu_binary accepts the folder too: so must doctor."""
    exe = tmp_path / dockengines.GPU_BIN
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setenv(dockengines.GPU_ENV, str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert _vina_gpu_tool().found()


def test_f293_an_env_var_pointing_nowhere_is_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv(dockengines.GPU_ENV, str(tmp_path / "missing"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    tool = _vina_gpu_tool()
    assert not tool.found()
    assert tool.location() == "-"


def test_f293_the_env_var_name_is_the_one_the_engine_reads():
    assert _vina_gpu_tool().env_var == dockengines.GPU_ENV
