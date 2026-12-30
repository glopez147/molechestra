"""progress.py - what the console tells a person while molechestra runs.

Asked for by the project (2026-10-13): so that you can tell where each run is. The
console used to print every full command and every output line of the tools
(thousands of them with pdb2pqr, tleap or MCPB), with no stage counter and no
timings, and the QM calculations went silent for hours. Here:

  * `header`/`footer`: each stage opens with [i/n], what it does and the time,
    and closes with how long it took;
  * `heartbeat`: while a long calculation runs, a periodic notice with the
    elapsed time and, if it can be read, the real progress (`opt_progress`,
    `gradient_progress`).

The raw output of the tools is still complete in the file log (DEBUG) and on
the console with --verbose (see shell._stream).
"""
from __future__ import annotations

import logging
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable

from .paths import getenv

LOG = logging.getLogger("molechestra")

#: how often a long calculation reports in (s). MOLECHESTRA_HEARTBEAT changes it.
#: The old names MDPREP_HEARTBEAT and MDPREP_LATIDO still work, with a warning
#: (paths.getenv).
HEARTBEAT_S = float(getenv("MOLECHESTRA_HEARTBEAT") or "120")

#: what each stage does, in one line (the keys are those of molechestra.STAGES)
DESCRIPTION = {
    "separate": "separate protein, cofactor, metals and waters from the crystal",
    "protonate": "protonate the protein at a fixed pH (PDB2PQR/PROPKA)",
    "ligprep": "build the ligand in 3D from the SMILES",
    "recprep": "prepare the receptor for docking",
    "dock": "dock the ligand (AutoDock Vina)",
    "param": "parameterise ligand, cofactor, residues and metals",
    "placepose": "choose the docking pose",
    "assemble": "assemble the complex",
    "tleap": "solvate, neutralise and build the topology (tleap)",
    "validate": "validate the topology before the MD",
    "md-inputs": "write the MD inputs",
}


def clock() -> str:
    return datetime.now().strftime("%H:%M")


def duration(secs: float) -> str:
    secs = int(round(secs))
    if secs < 60:
        return f"{secs} s"
    if secs < 3600:
        return f"{secs // 60} min {secs % 60:02d} s"
    return f"{secs // 3600} h {(secs % 3600) // 60:02d} min"


def header(i: int, n: int, stage: str) -> None:
    LOG.info("")
    LOG.info("[%d/%d] %s - %s  (%s)", i, n, stage,
             DESCRIPTION.get(stage, ""), clock())


def footer(stage: str, secs: float) -> None:
    LOG.info("      %s finished in %s", stage, duration(secs))


@contextmanager
def heartbeat(what: str, every: float | None = None,
              detail: Callable[[], str | None] | None = None):
    """While the block runs, every `every` seconds: '... what: still going (t)'
    plus whatever progress `detail` returns (if it fails, it is left out)."""
    every = HEARTBEAT_S if every is None else every
    t0 = time.time()
    stop = threading.Event()

    def notify():
        while not stop.wait(every):
            extra = ""
            if detail:
                try:
                    d = detail()
                    extra = f" - {d}" if d else ""
                except Exception:      # noqa: BLE001 - the notice breaks nothing
                    extra = ""
            LOG.info("      ... %s: still going (%s)%s", what,
                     duration(time.time() - t0), extra)

    thread = threading.Thread(target=notify, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


# --------------------------------------------------------------------------- #
# Progress read from the Psi4 files                                            #
# --------------------------------------------------------------------------- #
_STEP = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+\S+\s+(?:\S\s+)?([0-9.eE+-]+)")


def opt_progress(folder: Path) -> str | None:
    """'step N, E = x Ha, max force y' from the last optking line."""
    folder = Path(folder)
    out = folder / "opt.psi4.out"
    if not out.exists():
        return None
    last = None
    for line in out.read_text(errors="replace").splitlines():
        if line.rstrip().endswith("~"):
            m = _STEP.match(line)
            if m:
                last = m
    if not last:
        return "starting"
    step, e, fmax = last.group(1), float(last.group(2)), float(last.group(3))
    txt = f"step {step}, E = {e:.5f} Ha, max force {fmax:.1e}"
    std = folder / "opt.stdout"
    if std.exists():
        restarts = re.findall(r"restart (\d+)/", std.read_text(errors="replace"))
        if restarts:
            txt += f" (restart {restarts[-1]})"
    return txt


def gradient_progress(folder: Path, total: int) -> str:
    """How many gradients of the partial Hessian Psi4 has already finished."""
    done = 0
    for f in Path(folder).glob("grads*/grads*.psi4.out"):
        done += f.read_text(errors="replace").count("-Total Gradient:")
    return f"{done}/{total} gradients"
