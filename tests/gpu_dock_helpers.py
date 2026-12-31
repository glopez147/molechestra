"""Shared helpers for the tests of the GPU docking engine (F194, F290, F291).

Not a test module (no `test_` prefix): pytest does not collect it, and the
tests import it by name because `tests/` has no `__init__.py` (pytest's
default `prepend` import mode puts this folder in sys.path).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from molechestra import dockengines, dockparams

#: a minimal multi-model pdbqt as the binary writes it (3 decimals: F193 patch)
OUTPUT = (
    "MODEL 1\n"
    "REMARK VINA RESULT:    -8.628      0.000      0.000\n"
    "ATOM      1  C   UNL     1      -4.219   1.004  -1.303  "
    "1.00  0.00     0.015 C\n"
    "ENDMDL\n"
)

#: the F194 failure as `run_script` raises it. The two binary lines are the
#: ones seen on the GPU station (RTX 5080, 2026-11-23).
CL_HOST_MEMORY_ERROR = (
    "[dock] the external command failed with exit code 255.\n"
    "  Command: bash /tmp/scripts/dock_gpu_dock_out.sh\n"
    "  Last output lines:\n"
    "    Using random seed: 42\n"
    "    \n"
    "    Err-6:CL_OUT_OF_HOST_MEMORY\n"
)

#: F290 as seen on the GPU station inside the conda env, 2026-11-23: the last lines
#: the binary printed before dying, verbatim.
CL_NO_PLATFORM_ERROR = (
    "[dock] the external command failed with exit code 255.\n"
    "  Command: /usr/bin/bash /tmp/w/scripts/dock_gpu_dock_out.sh\n"
    "  Last output lines:\n"
    "    Using single ligand docking mode\n"
    "    \n"
    "    Reading input ... done.\n"
    "    Setting up the scoring function ... done.\n"
    "    Using heuristic search_depth\n"
    "    Analyzing the binding site ... done.\n"
    "    \n"
    "    Err-1001:CL_PLATFORM_NOT_FOUND_KHR\n"
)


def opencl_error(code: int, name: str) -> str:
    """Any other OpenCL error, in the format `checkErr` of the binary prints
    (`OpenCL/src/wrapcl.cpp`: "\\nErr<code>:<name>")."""
    return (
        "[dock] the external command failed with exit code 255.\n"
        "  Command: bash /tmp/scripts/dock_gpu_dock_out.sh\n"
        "  Last output lines:\n"
        "    Using random seed: 42\n"
        "    \n"
        f"    Err{code}:{name}\n"
    )


def args(**kw) -> argparse.Namespace:
    base = {"dock_preset": None, "exhaustiveness": None, "poses": None,
            "energy_range": None, "min_rmsd": None, "dock_runs": None,
            "spacing": None, "max_evals": None, "seed": None, "sf": None,
            "dock_engine": None, "vina_gpu_bin": None, "gpu_thread": None,
            "gpu_search_depth": None, "gpu_box_limit": None, "box": None,
            "no_ligand": False,
            # F928: grouped screening (one invocation per batch of ligands)
            "gpu_screen": False, "gpu_batch_size": None,
            "gpu_mem_limit": None, "output": None}
    base.update(kw)
    return argparse.Namespace(**base)


def fake_binary(tmp_path: Path) -> Path:
    d = tmp_path / "vinagpu"
    d.mkdir(exist_ok=True)
    exe = d / dockengines.GPU_BIN
    exe.write_text("#!/bin/sh\nexit 0\n")
    for k in dockengines.GPU_KERNELS:
        (d / k).write_bytes(b"\x00kernel")
    return exe


def fake_ligand(tmp_path: Path) -> Path:
    lig = tmp_path / "lig.pdbqt"
    lig.write_text(
        "ATOM      1  C   UNL     1      -4.219   1.004  -1.303  "
        "1.00  0.00     0.015 C\n", encoding="utf-8")
    return lig


def gpu_dp(exe: Path):
    dp = dockparams.resolve(args())
    dp.engine, dp.gpu_bin = "vina-gpu", str(exe)
    return dp


def work_dir(tmp_path: Path, candidates: list[dict] | None = None) -> Path:
    """A work dir with what `s05_dock.dock` reads: receptor, ligand and
    center.json (one box, or several candidate boxes)."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "receptor.pdbqt").write_text("x")
    (work / "lig.pdbqt").write_text("x")
    data = {"center": [0, 0, 0], "box": [20, 20, 20], "source": "test"}
    if candidates:
        data["candidates"] = candidates
    (work / "center.json").write_text(json.dumps(data))
    return work


def run_dock_stage(work: Path, ns) -> tuple[dict, dict]:
    """Run the real `dock` stage; return (dock_candidates.json,
    dock_energies.json)."""
    from molechestra import s05_dock
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    ctx = Ctx(args=ns, paths=Paths(work), state=State(work), work=work)
    s05_dock.dock(ctx)
    cand = json.loads((work / "dock_candidates.json").read_text())
    energies = json.loads((work / "dock_energies.json").read_text())
    return cand, energies
