"""memembed_worker.py - orients a structure with packmol-memgen's pymemembed,
SEEDED (F747).

THIS FILE IS NOT IMPORTED FROM molechestra TO RUN.
---------------------------------------------
It runs in packmol-memgen's own interpreter (the one in the shebang of
`packmol-memgen`), like `pdb2pqr_worker.py` and `resp_worker.py`, and imports
nothing from `molechestra`. `membrane_orient.orient_with_memembed` calls it when
the method is `--membrane-orient memembed`, and then hands the oriented
complex to packmol-memgen as pre-oriented.

WHY
---
packmol-memgen 2026.3.25 (AmberTools 26) orients with pymemembed and has no
option to seed it (its `--random` is PACKMOL's). pymemembed's genetic
algorithm draws the initial population from numpy's global generator
(`optimizers.run_ga`, `np.random.uniform`) and crossover, mutation and
selection from numba's own generator inside jitted functions
(`batch_crossover`, `batch_mutate`, `batch_rank_selection`), which is a
separate state that `np.random.seed` called from Python does not touch: it is
seeded from a jitted function. With `cpus > 1` `run_ga_multi` runs the five
GA runs in spawned processes that re-seed from OS entropy (`_run_single_ga`:
`np.random.seed()`), so the run here is serial: `cpus = 1`, packmol-memgen's
own default, which molechestra never changed.

The call is the one packmol-memgen makes (`main.py`, `pymemembed_align` ->
`memembed_align_replacement`) with molechestra's options: `keepligs=True`
(molechestra passes `--keepligs`), `opt="3"` (`--mem_opt` default: GA x 5, the best
kept), `barrel=False` (molechestra never passes `--barrel`), `n_ter` as given.

Usage: python -I memembed_worker.py --pdb IN.pdb --n-ter in|out --seed N
       --json OUT.json
Writes, next to IN.pdb, pymemembed's `<stem><n_ter>_EMBED.pdb`,
`<stem><n_ter>_EMBED_ligs.pdb` and `<stem><n_ter>_memembed.log`, and OUT.json
with the seed, the threads, the energy and the versions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


class _Shim:
    """What memembed_align_replacement reads from PACKMOLMemgen."""
    cpus = 1


def seed_all(seed: int) -> None:
    """numpy's global generator and numba's (separate states)."""
    import numba
    import numpy as np

    @numba.njit
    def _numba_seed(s):
        np.random.seed(s)

    np.random.seed(seed)
    _numba_seed(seed)


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    try:
        from packmol_memgen.__version__ import __version__ as v
        out["packmol_memgen"] = v
    except Exception:                       # noqa: BLE001 - recorded as None
        out["packmol_memgen"] = None
    import numba
    import numpy
    out["numpy"], out["numba"] = numpy.__version__, numba.__version__
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--n-ter", choices=("in", "out"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args(argv)

    from packmol_memgen.lib.pymemembed.memembed_wrapper import (
        memembed_align_replacement)
    seed_all(args.seed)
    pdb = os.path.abspath(args.pdb)
    out = memembed_align_replacement(_Shim(), pdb, keepligs=True,
                                     n_ter=args.n_ter, opt="3", barrel=False,
                                     overwrite=True)
    embed = str(out).replace("_EMBED_ligs.pdb", "_EMBED.pdb")
    energy = None
    with open(embed, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("HEADER MEMBRANE_ENERGY"):
                energy = float(line.split()[-1])
                break
    info = {"seed": args.seed, "threads": _Shim.cpus, "opt": "3",
            "barrel": False, "n_ter": args.n_ter, "energy": energy,
            "oriented_pdb": os.path.basename(str(out)), **_versions()}
    with open(args.json, "w", encoding="utf-8") as g:
        json.dump(info, g, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
