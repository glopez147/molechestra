"""'run' subcommand - run the MD through the run_replicas.sh orchestrator (spec §11).

It is not part of the 'all' preparation chain. It runs on systems that are
ALREADY prepared (prmtop/inpcrd present). Minimum precondition: each system
folder has *.prmtop and *.inpcrd; the .in files and run_replicas.sh are
generated with 'md-inputs' if they are missing.

Engine pmemd.cuda (GPU production, licensed machine) or sander (CPU tests).
"""

from __future__ import annotations

import logging
from pathlib import Path

from .context import Ctx
from .errors import PreflightError, StageError
from .shell import run, which

LOG = logging.getLogger("molechestra")


def run_md(ctx: Ctx) -> None:
    a = ctx.args
    engine = a.engine or "pmemd.cuda"

    # check the engine
    if which(engine) is None:
        from . import toolchain
        extra = ""
        if engine.startswith("pmemd"):
            amber = toolchain.by_key("amber")
            extra = (f"\n  Download (registration/licence): {amber.url}"
                     f"\n  Where to install it: {amber.where}")
        raise PreflightError(
            f"The engine '{engine}' is not on the PATH.\n"
            "  pmemd.cuda does NOT come with free AmberTools (GPU production "
            "needs licensed Amber + a CUDA build).\n"
            "  For tests use --engine sander (CPU, included in AmberTools)."
            + extra
            + "\n  'molechestra doctor' sums up what is missing and where to get it.")

    systems = [Path(s) for s in (a.systems or ["."])]
    for s in systems:
        if not s.exists():
            raise PreflightError(f"run: the system folder '{s}' does not exist.")
        prmtop = list(s.glob("*.prmtop"))
        inpcrd = list(s.glob("*.inpcrd"))
        if not prmtop or not inpcrd:
            raise PreflightError(
                f"run: '{s}' is missing *.prmtop / *.inpcrd. Prepare the system "
                "(molechestra all ...) or come in through 'md-inputs' with the "
                "topology ready.")
        if len(prmtop) > 1 or len(inpcrd) > 1:
            raise PreflightError(
                f"run: '{s}' holds more than one topology "
                f"({', '.join(sorted(p.name for p in prmtop + inpcrd))}). "
                "run_replicas.sh would not know which one to use: leave only "
                "the one of this system (the rest, in a subfolder).")

    # make sure run_replicas.sh is there (regenerate it with the current config)
    orchestrator = ctx.work / "run_replicas.sh"
    if not orchestrator.exists() or getattr(a, "regen_inputs", False):
        LOG.info("run: generating MD inputs / orchestrator with md-inputs...")
        from .s11_mdinputs import md_inputs
        if getattr(a, "no_clean", None) is None:
            a.no_clean = False
        md_inputs(ctx)

    argv = ["bash", str(orchestrator)] + [str(s) for s in systems]
    LOG.info("run: launching MD (engine=%s) on %d system(s) in the foreground...",
             engine, len(systems))
    from .sitecheck import GATE_EXIT, GATE_RECORD
    res = run(argv, stage="run", tag=engine, check=False)
    if res.returncode == GATE_EXIT:
        # F595: not a crash. The other replicas ran; the log of the script
        # says what was measured, the threshold and what to do.
        raise StageError(
            f"[run] the site gate of run_replicas.sh STOPPED the production of "
            f"at least one replica (exit {GATE_EXIT}, F595): its free ligand "
            "(--unrestrained-ligand) left the site during the equilibration, "
            "or its position could not be measured. The other replicas ran.\n"
            f"  The verdict of each one is in rep*/{GATE_RECORD}; the lines of "
            "the script say what was measured, the threshold, its source and "
            "what to do (they are in the log file under logs/; on the console "
            "only with --verbose).\n"
            "  To run that production anyway, on purpose: SKIP_SITE_GATE=1 in "
            "the environment, or md-inputs --no-site-gate.")
    if res.returncode != 0:
        tail = "\n".join(res.stdout.splitlines()[-30:]) or "(no output)"
        raise StageError(
            f"[run] run_replicas.sh failed with exit code {res.returncode}.\n"
            "  Last output lines:\n"
            + "\n".join(f"    {line}" for line in tail.splitlines()))
    # F791: GMAX is printed only by the minimisations, never by heat/md.out
    LOG.info("run: MD finished. Check its stability: GMAX at the end of "
             "each minimisation (mini*.out, next to the topology), and "
             "temperature, density and no NaN in rep*/heat.out, eq*.out and "
             "md.out.")
