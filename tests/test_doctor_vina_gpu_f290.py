"""F290 - `molechestra doctor` warns BEFORE running when the Vina-GPU binary would
see no OpenCL platform.

On the GPU station (RTX 5080, 2026-11-23) the conda env loaded its own ocl-icd, which reads only
$CONDA_PREFIX/etc/OpenCL/vendors, and the `ocl-icd-system` link to
/etc/OpenCL/vendors was missing: every GPU docking died with
Err-1001:CL_PLATFORM_NOT_FOUND_KHR. doctor now asks that very loader.

The GPU engine is optional: with no binary configured doctor says nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from gpu_dock_helpers import fake_binary

from molechestra import dockengines, install
from molechestra.errors import PreflightError


@pytest.fixture
def conda(monkeypatch, tmp_path):
    prefix = tmp_path / "env"
    (prefix / "lib").mkdir(parents=True)
    (prefix / "etc" / "OpenCL" / "vendors").mkdir(parents=True)
    lib = prefix / "lib" / "libOpenCL.so.1"
    lib.write_bytes(b"")
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    monkeypatch.delenv("OCL_ICD_VENDORS", raising=False)
    monkeypatch.setattr(dockengines, "opencl_lib_for", lambda b: str(lib))
    return prefix


def test_f290_without_a_binary_doctor_says_nothing(monkeypatch):
    def nothing(explicit=None):
        raise PreflightError("no binary")

    monkeypatch.setattr(dockengines, "find_gpu_binary", nothing)
    assert dockengines.gpu_opencl_report() is None
    assert install._vina_gpu_line() is None


def test_f290_conda_loader_without_the_link_is_reported_with_the_fix(
        conda, tmp_path, monkeypatch):
    monkeypatch.setattr(dockengines, "count_opencl_platforms", lambda lib: 0)
    ok, text = dockengines.gpu_opencl_report(fake_binary(tmp_path))
    vendors = conda / "etc" / "OpenCL" / "vendors"
    assert ok is False
    assert "F290" in text and "CL_PLATFORM_NOT_FOUND_KHR" in text
    assert f"{vendors}: 0 .icd file(s)" in text
    assert f"ln -s /etc/OpenCL/vendors {vendors}/ocl-icd-system" in text
    assert "OCL_ICD_VENDORS=/etc/OpenCL/vendors" in text


def test_f290_with_the_link_the_icds_behind_it_are_counted(conda, tmp_path):
    """The link is a FOLDER link: the .icd files are one level down."""
    sysdir = tmp_path / "etc_OpenCL_vendors"
    sysdir.mkdir()
    (sysdir / "nvidia.icd").write_text("libnvidia-opencl.so.1\n")
    link = conda / "etc" / "OpenCL" / "vendors" / "ocl-icd-system"
    try:
        link.symlink_to(sysdir, target_is_directory=True)
    except OSError:
        pytest.skip("this system cannot create symlinks")
    assert dockengines.count_icd_files(link.parent) == 1


def test_f290_platforms_found_is_ok(conda, tmp_path, monkeypatch):
    monkeypatch.setattr(dockengines, "count_opencl_platforms", lambda lib: 1)
    ok, text = dockengines.gpu_opencl_report(fake_binary(tmp_path))
    assert ok is True
    assert "[ok]" in text and "1 OpenCL platform" in text


def test_f290_outside_conda_the_system_folder_is_named(tmp_path, monkeypatch):
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("OCL_ICD_VENDORS", raising=False)
    monkeypatch.setattr(dockengines, "opencl_lib_for",
                        lambda b: "/usr/lib/x86_64-linux-gnu/libOpenCL.so.1")
    monkeypatch.setattr(dockengines, "count_opencl_platforms", lambda lib: 0)
    ok, text = dockengines.gpu_opencl_report(fake_binary(tmp_path))
    assert ok is False
    assert str(Path("/etc/OpenCL/vendors")) in text
    assert "ln -s" not in text


def test_f290_ocl_icd_vendors_wins(conda, tmp_path, monkeypatch):
    monkeypatch.setenv("OCL_ICD_VENDORS", str(tmp_path / "mine"))
    assert dockengines.opencl_vendors_dir("/whatever/libOpenCL.so.1") == \
        tmp_path / "mine"


def test_f290_a_loader_that_fails_is_reported_not_raised(conda, tmp_path,
                                                         monkeypatch):
    def boom(lib):
        raise OSError("cannot load libOpenCL.so.1")

    monkeypatch.setattr(dockengines, "count_opencl_platforms", boom)
    ok, text = dockengines.gpu_opencl_report(fake_binary(tmp_path))
    assert ok is False
    assert "cannot load libOpenCL.so.1" in text


def test_f290_doctor_never_breaks_because_of_the_gpu_check(monkeypatch):
    def broken(binary=None):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(dockengines, "gpu_opencl_report", broken)
    assert install._vina_gpu_line() is None


def test_f290_ldd_output_is_parsed(monkeypatch, tmp_path):
    import subprocess

    class R:
        stdout = ("\tlibboost_system.so.1.77.0 => /b/libboost_system.so (0x1)\n"
                  "\tlibOpenCL.so.1 => /env/lib/libOpenCL.so.1 (0x7f)\n")

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert dockengines.opencl_lib_for(tmp_path / "bin") == \
        "/env/lib/libOpenCL.so.1"

    class NotFound:
        stdout = "\tlibOpenCL.so.1 => not found\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: NotFound())
    assert dockengines.opencl_lib_for(tmp_path / "bin") == "libOpenCL.so.1"
