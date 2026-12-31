"""dockengines.py - which ENGINE the docking comes from (`--dock-engine`).

molechestra knows how to dock in two ways, and both produce exactly the same
artefacts (a multi-model pdbqt + the list of affinities), so the rest of the
pipeline never finds out which one ran:

  * **vina-cpu** (DEFAULT): AutoDock Vina 1.2.7 through its python API
    (`from vina import Vina`). It is the engine ALL the validation of the
    project is made with (Astex redocking, PoseBusters, publishable presets),
    so it is the one in charge.
  * **vina-gpu** (optional): AutoDock-Vina-GPU 2.1 (`Vina-GPU-2.1` package of
    the DeltaGroupNJUPT group, Apache-2.0). It has NO python API: it is a
    binary invoked with arguments that writes a pdbqt. It is used when there is
    a GPU and speed is wanted (measured: ~15x on a ligand of 22 heavy atoms,
    ~25x on a larger one; see PROJECT §5.29).

WHY vina-gpu IS NOT THE DEFAULT
-------------------------------
Changing engine invalidates the docking validation of the project until it is
redone. The agreement between engines is MEASURED and it is good (dE
0.006-0.044 kcal/mol, RMSD between top-1 poses 0.27-0.32 A in 1OWE), but that
is one system, not the Astex redocking. Until that redocking is redone with the
new engine, vina-cpu is the default and vina-gpu is an explicit option.

REPRODUCIBILITY
---------------
The invariant of the project (fixed seeds) holds: `--seed` exists in
AutoDock-Vina-GPU 2.1 and determines the run. Measured on the lab server
(RTX 2080 SUPER) on 2026-11-19 with n = 12 runs and the same seed: affinity
-8.628 +/- 0.000 kcal/mol and RMSD
0.000 +/- 0.000 A between the 12 top-1 poses (the upstream repo does not
document `--seed`; that it works is a measured datum, not an assumption).

EXHAUSTIVENESS: THERE IS NO MAPPING, AND NONE IS INVENTED
---------------------------------------------------------
`--exhaustiveness` DOES NOT EXIST in Vina-GPU 2.1. Looking at the source
(`AutoDock-Vina-GPU-2.1/main/main.cpp`):

  * the console option is COMMENTED OUT (line 608) and the variable stays at
    `exhaustiveness = 1` (line 544), which is what is assigned to
    `par.num_tasks` (line 335). That is: in Vina CPU `exhaustiveness` is the
    number of independent Monte Carlo runs; in Vina-GPU that number is 1 and
    the parallelism comes from `--thread` (the number of "docking lanes").
  * `--search_depth` is the number of MC iterations per lane; if it is not
    passed, the binary uses a heuristic of its own that depends on the ligand
    (`(0.24*num_movable_atoms + 0.29*ligand_size - 3.41) * 1.5` with RILC-BFGS,
    main.cpp lines 317-323). **That heuristic IS the published equation**: the
    paper gives `search_depth = max(1, floor(0.36*N_atom + 0.44*N_rot - 5.11))`
    (Eq. 8) and the coefficients of the source times 1.5 give exactly that
    (0.24*1.5 = 0.36; 0.29*1.5 = 0.435 ~ 0.44; -3.41*1.5 = -5.115 ~ -5.11).
    The factor 1.5 applies because `rilc_bfgs` is **1 by default** in the
    binary (main.cpp 550 and 573) and molechestra does not change it.

molechestra's DEFAULTS ARE THE PUBLISHED PARAMETERS (verified 2026-11-20)
---------------------------------------------------------------------------
Table I ("Experimental settings") of Tang et al. gives, for the method
**AutoDock Vina-GPU 2.1**: `thread 8000`, `search depth heuristic`. That is
literally what molechestra runs: `GPU_DEFAULT_THREAD = 8000` and
`gpu_search_depth = 0`, which does NOT pass `--search_depth` and leaves the
heuristic (that is, Eq. 8). Checked in the Astex campaign with GPU: the logs
say `thread=8000 search_depth=heuristic` and the binary prints "Using heuristic
search_depth" in 81 of them.

  -> There is nothing to "raise to the publication values": they already are
     those. The other rows of Table I are of OTHER methods (QuickVina2-GPU 2.1:
     thread 5000, search_depth 1; QuickVina-W-GPU 2.1: thread 8000,
     search_depth 5) and do not apply to this engine.
  -> The paper does **not** recommend any search_depth above the heuristic nor
     a thread above 8000, and it publishes no search_depth scan for 2.1.
     Raising them would be an experiment of ours, without published backing.

Source: Tang, Chen, Lin, Lin, Wang, Chen, Chen, Yang, Wu, "Vina-GPU 2.1:
towards further optimizing docking speed and precision of AutoDock Vina and
its derivatives", bioRxiv 2023.11.04.565429 (Table I and Eq. 8, section III.A);
revised version: IEEE/ACM Trans. Comput. Biol. Bioinform. 2024,
doi 10.1109/TCBB.2024.3467127.

The STRUCTURAL analogue of `exhaustiveness` is `--thread`, but there is no
published or measured NUMERICAL equivalence: the scan done on the lab server
(thread 1000/2000/4000/8000 x search_depth 0/10/26/50/100, 3 repetitions per
point, `resultados/barrido.csv`) gives top-1 affinities between -8.52 and -8.65
kcal/mol, that is, ALL of them within the spread produced by changing the seed
at one and the same point (-8.605 +/- 0.020, n = 12). With that datum it cannot
be claimed that "exhaustiveness 32" is equivalent to such and such `--thread`.

  -> DECISION: no mapping is invented. With `--dock-engine vina-gpu`,
     `--exhaustiveness` DOES NOT APPLY (a warning is issued if it was passed
     explicitly) and the ones in charge are `--gpu-thread` and
     `--gpu-search-depth`, with the defaults of the binary itself (thread 8000;
     heuristic search_depth).

HARD LIMITS OF THE BINARY (all read from the source, not estimated)
-------------------------------------------------------------------
  * box: the upstream Makefile compiles with `-DSMALL_BOX`, which in
    `OpenCL/inc/kernel2.h` is documented as "docking box size <= 30x30x30";
    with `-DLARGE_BOX` it goes to <= 70x70x70. molechestra aborts before running if
    the box does not fit (and `--gpu-box-limit` declares a binary compiled
    LARGE_BOX).
  * `--thread`: the upstream README says "preferably less than 10000".
  * `min_rmsd` is FIXED at 1.0 (main.cpp 332 and 237/386): there is no option.
  * the grid spacing is FIXED at 0.375 A (main.cpp 769): there is no option.
  * there is no `--scoring` (vinardo is impossible), no `--max_evals`, no
    `--cpu`.

Any of those asked for differently aborts with instructions BEFORE burning GPU,
instead of running something that is not what was asked for.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from .errors import PreflightError, StageError
from .paths import getenv

LOG = logging.getLogger("molechestra")

#: engines molechestra knows how to run. The first one is the default.
ENGINES = ("vina-cpu", "vina-gpu")
DEFAULT_ENGINE = "vina-cpu"


@dataclass(frozen=True)
class Engine:
    """F411: what an engine CAN do, as data.

    The capabilities used to be 22 string comparisons spread over 8 files
    (`dp.engine == "vina-gpu"`, `!= "vina-cpu"`...). Each one was really asking
    about a capability, so adding an engine meant finding the 22 places, and
    two of them could answer differently about the same thing.

    Nothing here is a guess: `source` says where each answer comes from.
    """

    name: str
    note: str                 #: one line for --help
    source: str               #: where the capabilities below were measured
    #: does --exhaustiveness apply? (the GPU binary does NOT read it)
    exhaustiveness: bool
    #: does it take a flexible receptor (--flex-residues)?
    flex_residues: bool
    #: does it take more than one ligand in the same run (--extra-ligand)?
    multi_ligand: bool
    #: does it go through the python module `vina` (vs. an external binary)?
    python_api: bool
    #: does it take the GPU device (lock, retries, md5 of its binary)?
    gpu: bool


REGISTRY = {
    "vina-cpu": Engine(
        name="vina-cpu",
        note="AutoDock Vina 1.2.7 through the python API; it is the engine "
             "the validation of the project is made with (default)",
        source="AutoDock Vina 1.2.7, python API (Eberle-Pinzon et al. 2021); "
               "multi-ligand and flexible receptor are options of that API",
        exhaustiveness=True, flex_residues=True, multi_ligand=True,
        python_api=True, gpu=False),
    "vina-gpu": Engine(
        name="vina-gpu",
        note="AutoDock-Vina-GPU 2.1 (OpenCL binary): ~15-25x faster, but "
             "the docking validation of the project is NOT redone with it",
        source="AutoDock-Vina-GPU 2.1 (Tang et al. 2024) read in its source: "
               "`exhaustiveness` is commented out in main.cpp and num_tasks "
               "stays at 1 (F221); it takes ONE --ligand and has no option "
               "for a flexible receptor",
        exhaustiveness=False, flex_residues=False, multi_ligand=False,
        python_api=False, gpu=True),
}

#: kept for compatibility: the note of each engine, which --help prints
ENGINE_NOTES = {name: e.note for name, e in REGISTRY.items()}


def engine(name: str) -> Engine:
    """The engine `name`. KeyError if nobody knows it: answering "it does not
    support it" for an unknown engine would turn off the checks in silence."""
    return REGISTRY[str(name or DEFAULT_ENGINE).lower()]


def supports(name: str, capability: str) -> bool:
    """Does the engine `name` have `capability`? (see the fields of `Engine`).

    A capability that does not exist is an AttributeError, not a False: it is a
    mistake in the caller and it has to be noisy."""
    value = getattr(engine(name), capability)
    if not isinstance(value, bool):
        raise AttributeError(
            f"'{capability}' is not a capability of an engine, it is "
            f"{type(value).__name__}")
    return value

# --------------------------------------------------------------------------- #
# Constants of the Vina-GPU binary. EACH ONE WITH ITS SOURCE.                  #
# --------------------------------------------------------------------------- #

#: name of the executable the AutoDock-Vina-GPU-2.1 Makefile compiles
GPU_BIN = "AutoDock-Vina-GPU-2-1"

#: environment variable to tell molechestra where it is (the binary or its directory)
GPU_ENV = "MOLECHESTRA_VINA_GPU"

#: precompiled OpenCL kernels the binary needs in --opencl_binary_path
#: (README: "make sure the Kernel1_Opt.bin file and Kernel2_Opt.bin file is
#: located in the dir specified by --opencl_binary_path")
GPU_KERNELS = ("Kernel1_Opt.bin", "Kernel2_Opt.bin")

#: GNU time (Debian/Ubuntu package `time`). `-v` prints "Maximum resident set
#: size (kbytes)" of the ONE command it ran, which is the only way of getting
#: the peak memory of a single invocation from outside it (F961:
#: getrusage(RUSAGE_CHILDREN) answers a different question).
GNU_TIME = "/usr/bin/time"

#: upstream default of --thread (README, Usage table: "8000 for others")
GPU_DEFAULT_THREAD = 8000

#: README, Limitation table: "--thread ... preferably less than 10000"
GPU_THREAD_MAX = 10000

#: main.cpp:684-685 `throw usage_error("thread must be at least 1000")`. It is
#: a HARD floor of the binary (it aborts), not a recommendation like the
#: ceiling above.
GPU_THREAD_MIN = 1000

#: OpenCL/inc/kernel2.h: "#ifdef SMALL_BOX  // docking box size <= 30x30x30"
GPU_BOX_MAX_SMALL = 30.0

#: OpenCL/inc/kernel2.h: "#ifdef LARGE_BOX  // docking box size <= 70x70x70"
GPU_BOX_MAX_LARGE = 70.0

#: the ONLY two values --gpu-box-limit can take: they are the two ways the
#: binary can be compiled (-DSMALL_BOX / -DLARGE_BOX), not a continuum.
#: Declaring any other number does not change the binary: it changes what
#: molechestra lets through to a kernel with FIXED-size arrays (kernel2.h:33-39,
#: MAX_NUM_OF_GRID_MI/MJ/MK = 128).
GPU_BOX_LIMITS = (GPU_BOX_MAX_SMALL, GPU_BOX_MAX_LARGE)

#: main.cpp:332 `par.mc.min_rmsd = 1.0;` (and out_min_rmsd = 1 in 237/386)
GPU_MIN_RMSD = 1.0

#: main.cpp:769 `const fl granularity = 0.375;`
GPU_SPACING = 0.375

#: at least 8 MB of stack (README, Linux section: "At least 8M stack size is
#: needed. To change the stack size, use `ulimit -s 8192`")
GPU_STACK_KB = 8192

#: OpenCL/inc/kernel2.h: `#define MAX_NUM_OF_ATOMS 130`. The check in the
#: binary is `if (m.atoms.size() >= MAX_NUM_OF_ATOMS) throw ...` (F931:
#: `lib/main_procedure_cl.cpp`), so 130 atoms ALREADY fail: the last one that
#: goes through is 129. The upstream says the same in issue #45: "your ligand
#: is too large with more than 300 atoms, which would cause OOM for our V100
#: GPU... The maximum number of atoms for our V100 GPU is 130".
GPU_MAX_ATOMS = 130

#: OpenCL/inc/kernel2.h: `#define MAX_NUM_OF_LIG_TORSION 48`, checked the same
#: way (`>=`) over `tmp.c.ligands[0].torsions.size()`.
GPU_MAX_TORSIONS = 48

# --------------------------------------------------------------------------- #
# F194: the ONE failure of the binary that is worth retrying                   #
# --------------------------------------------------------------------------- #
#: The OpenCL runtime of the NVIDIA driver sometimes kills the binary with
#: `Err-6:CL_OUT_OF_HOST_MEMORY` right AFTER it prints "Using random seed: N"
#: and BEFORE it computes anything: no pdbqt is written. Measured on the lab server on
#: 2026-11-19: 3 failures in 19 invocations (and then 0 in 580, which is
#: exactly why the cause is still unknown; see F194 in ANALISIS.md).
#:
#: Why retrying is legitimate HERE and only here: the run carries a FIXED seed,
#: and the binary died before starting the search, so the retry runs the very
#: same command with the very same seed and produces the very same result the
#: failed invocation would have produced. It is not a different sample, and the
#: n of the convergence measurement is not inflated.
#:
#: It is NOT silent: every retry is a WARNING naming F194, and if the retries
#: run out the stage fails exactly as before.
GPU_RETRY_ERRORS = ("CL_OUT_OF_HOST_MEMORY",)

#: total attempts (the first one + 2 retries). The number is CHOSEN, not
#: derived: the hypothesis of F194 is a race/leak of the OpenCL runtime
#: between close invocations, i.e. CORRELATED failures, so the naive
#: 0.158^3 of independent trials does not apply and no residual probability is
#: claimed. Two retries are enough to get past a transient and short enough
#: that a loop never hides an engine that is simply broken.
GPU_RETRY_ATTEMPTS = 3

#: seconds between attempts. The hypothesis of F194 is a race/leak of the
#: OpenCL runtime between invocations close in time, so retrying instantly
#: would be the worst possible moment. It is NOT a measured recovery time:
#: nobody knows what the driver is doing.
GPU_RETRY_PAUSE = 10.0


def resolve_engine(args) -> str:
    """Name of the engine asked for, validated. The console wins (see
    pipeline.inherit_args: `dock_engine` is in STAGE_ARGS['dock'], so it is
    inherited from state.json)."""
    name = (getattr(args, "dock_engine", None) or DEFAULT_ENGINE).lower()
    if name not in ENGINES:
        raise PreflightError(
            f"--dock-engine '{name}' does not exist. Options: "
            f"{', '.join(ENGINES)}.\n"
            "  " + "\n  ".join(f"{k}: {v}" for k, v in ENGINE_NOTES.items()))
    return name


# --------------------------------------------------------------------------- #
# Locating the binary                                                          #
# --------------------------------------------------------------------------- #
def find_gpu_binary(explicit: str | None = None) -> Path:
    """Return the path of the AutoDock-Vina-GPU 2.1 binary.

    Order: --vina-gpu-bin > $MOLECHESTRA_VINA_GPU > the PATH. It fails with the full
    recipe if it is not there: it is NOT installable with conda (there is no
    package), it has to be compiled.
    """
    cands: list[Path] = []
    for raw in (explicit, getenv(GPU_ENV)):
        if not raw:
            continue
        p = Path(raw).expanduser()
        cands += [p, p / GPU_BIN]
    found = shutil.which(GPU_BIN)
    if found:
        cands.append(Path(found))
    for c in cands:
        if c.is_file():
            return c.resolve()
    raise PreflightError(gpu_install_hint())


def gpu_install_hint() -> str:
    """How to get the binary. It is used in the error and in `molechestra doctor`."""
    return (
        f"the AutoDock-Vina-GPU 2.1 binary ('{GPU_BIN}') was not found.\n"
        "  It is NOT installed with conda: there is no package, it has to be "
        "compiled (Apache-2.0, no registration).\n"
        "    1) git clone https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1\n"
        "    2) boost 1.77 and the OpenCL of the driver (CUDA for NVIDIA) are "
        "needed\n"
        "    3) cd Vina-GPU-2.1/AutoDock-Vina-GPU-2.1 && adjust "
        "BOOST_LIB_PATH / OPENCL_LIB_PATH / GPU_PLATFORM in the Makefile\n"
        "    4) 'make clean && make source' the first time (it compiles the "
        f"kernels and leaves {', '.join(GPU_KERNELS)});\n"
        "       then 'make clean && make' for the fast version\n"
        f"  Tell molechestra where it ended up:  export {GPU_ENV}=<dir>/{GPU_BIN}\n"
        "    (or pass --vina-gpu-bin, or leave the binary in the PATH)\n"
        "  If you have no GPU or do not want to compile it: --dock-engine "
        "vina-cpu (default).")


#: seconds the binary is given to answer `--help` (F231). It only parses
#: options and writes to stdout: if it does not answer within that time, what
#: is happening is not "it is slow", it is that something is wrong and it is
#: worth saying so.
GPU_HELP_TIMEOUT = 60


def check_gpu_runnable(binary: Path) -> None:
    """Check that the binary STARTS, not only that the file exists (F231).

    The Vina-GPU binary is dynamically linked against the boost it was compiled
    with. If that boost is not in the LD_LIBRARY_PATH, the loader kills it
    before main: exit code 127 and a stderr that says exactly which library is
    missing. Without this check that stderr is lost and the only thing left is
    '[dock] the external command failed with exit code 127.', repeated once per
    run and AFTER receptor and ligand have been prepared.
    """
    import subprocess

    binary = Path(binary)
    try:
        p = subprocess.run([str(binary), "--help"],          # noqa: S603
                           capture_output=True, text=True,
                           timeout=GPU_HELP_TIMEOUT)
    except OSError as e:
        raise PreflightError(
            f"{binary} could not be executed: {e}.\n"
            "  The file is there, but the system does not run it "
            "(permissions, architecture or interpreter).\n"
            "  If you have no GPU: --dock-engine vina-cpu (default).") from e
    except subprocess.TimeoutExpired as e:
        raise PreflightError(
            f"{binary} --help did not answer in {GPU_HELP_TIMEOUT} s. It only "
            "has to print its options: if it hangs there, the problem is with "
            "the binary or the OpenCL driver, not with the docking.\n"
            "  In the meantime: --dock-engine vina-cpu (default).") from e
    if p.returncode == 0:
        return
    said = (p.stderr or p.stdout or "").strip()
    detail = f"\n  What the binary said:\n    {said}" if said else ""
    recipe = ""
    if "error while loading shared libraries" in said:
        recipe = (
            "\n  That is the loader, not the docking: a shared library is "
            "missing. Add the directory that has it to the LD_LIBRARY_PATH,\n"
            "  typically the boost you compiled with "
            "(<Vina-GPU-2.1>/../boost_1_77_0/stage/lib):\n"
            "    export LD_LIBRARY_PATH=<that dir>:$LD_LIBRARY_PATH\n"
            "  CAREFUL with the order if you use conda: 'conda activate' "
            "OVERWRITES LD_LIBRARY_PATH with $CONDA_PREFIX/lib (where boost is "
            "usually another version,\n"
            "  with another soname). The export has to come AFTER the "
            "activate.")
    raise PreflightError(
        f"the binary {binary} is there, but it does not start: it finished "
        f"with exit code {p.returncode}.{detail}{recipe}\n"
        "  If you do not want to fight with that: --dock-engine vina-cpu "
        "(default).")


#: GLUE atom types that Meeko writes (`G0`/`CG0`, `G1`/`CG1`...) when it OPENS
#: a ring so it can be sampled. CAREFUL, the trigger is NOT "macrocycle" in the
#: chemical sense (>= 12): it is Meeko's `min_ring_size`, **7 by default**, that
#: is, any non-aromatic ring of 7 atoms or more. Measured with meeko 0.7.1:
#: cycloheptanol, cyclooctane and **diazepam** carry glue; cyclohexanol and
#: paracetamol do not.
#:
#: Vina CPU 1.2 understands them -it keeps the ring closed with an attractive
#: potential between the CG/G pairs throughout the search, not at the end-
#: (Eberhardt et al., J. Chem. Inf. Model. 2021, 61, 3891, which lists
#: macrocycle flexibility among the novelties of 1.2.0; the CG0-CG3/G0-G3 types
#: are in the vina 1.2.7 binary). AutoDock-Vina-GPU 2.1 does NOT: its type table
#: does not have them (`grep -rn CG0` in its code gives nothing) and it aborts
#: on parsing the ligand. The Astex redocking with a 25 A box run on GPU found
#: it (F233): 1MZC and 1U4D.
#:
#: It is read by COLUMN and not with a regex over the line: in the PDBQT the
#: AutoDock type is at column 78 onwards (Meeko, `writer.py`), and that way it
#: does not matter whether the record is ATOM or HETATM nor how many digits the
#: glue index has.
_TYPE_COL = 77
_RE_GLUED_TYPE = re.compile(r"C?G\d+")


def glued_types(pdbqt_text: str) -> list[str]:
    """The Meeko glue types that appear in a PDBQT."""
    types = set()
    for line in pdbqt_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        kind = line[_TYPE_COL:].strip()
        if _RE_GLUED_TYPE.fullmatch(kind):
            types.add(kind)
    return sorted(types)


def gpu_ligand_size(pdbqt_text: str) -> tuple[int, int]:
    """(movable atoms, torsions) of a ligand PDBQT, as the binary counts them.

    The atoms are the ATOM/HETATM records (in a ligand PDBQT they are exactly
    the movable atoms of the Vina `model`, the receptor being `grid_atoms`)
    and the torsions are the BRANCH records (one torsion each, which is what
    `c.ligands[0].torsions.size()` counts)."""
    atoms = torsions = 0
    for line in pdbqt_text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            atoms += 1
        elif line.startswith("BRANCH"):
            torsions += 1
    return atoms, torsions


def check_gpu_ligand_size(pdbqt_text: str, name: str) -> None:
    """F931: abort if the ligand is over a HARD limit of the compiled kernel.

    Both limits are `#define`s of `OpenCL/inc/kernel2.h` and both are checked
    with `>=` inside the binary. What happens if they are not checked here
    depends on the mode and in both cases it is bad: docking a single ligand
    the binary throws and dies AFTER taking the GPU; inside a
    `--ligand_directory` the per-ligand `try/catch` swallows it ("Skipping
    this ligand and continuing with the next one", on stderr) and the
    screening simply comes back with one result fewer."""
    atoms, torsions = gpu_ligand_size(pdbqt_text)
    if atoms >= GPU_MAX_ATOMS:
        raise PreflightError(
            f"the ligand {name} has {atoms} atoms and AutoDock-Vina-GPU 2.1 "
            f"accepts fewer than {GPU_MAX_ATOMS} (MAX_NUM_OF_ATOMS of "
            "OpenCL/inc/kernel2.h, checked with '>=' in "
            "lib/main_procedure_cl.cpp).\n"
            "  It is a limit of the COMPILED kernel, not of the command "
            "line: raising it means editing kernel2.h and recompiling (and "
            "every buffer grows with it).\n"
            "  Options: --dock-engine vina-cpu (the default, with no such "
            "limit), or leave this ligand out of the screening.")
    if torsions >= GPU_MAX_TORSIONS:
        raise PreflightError(
            f"the ligand {name} has {torsions} rotatable bonds and "
            f"AutoDock-Vina-GPU 2.1 accepts fewer than {GPU_MAX_TORSIONS} "
            "(MAX_NUM_OF_LIG_TORSION of OpenCL/inc/kernel2.h).\n"
            "  Options: --dock-engine vina-cpu (the default), or leave this "
            "ligand out of the screening.")


def check_gpu_ligand(ligand) -> None:
    """Abort if the ligand carries an open ring the GPU engine cannot read.

    Without this the binary dies with "No valid ligands in the input directory"
    and exit code 1 -once per run and after preparing receptor and ligand-, and
    the real reason (a *parse error* over an atom type) is only visible with
    --verbose. The invariant is to fail early and with instructions.
    """
    ligand = Path(ligand)
    if not ligand.is_file():
        raise PreflightError(
            f"the prepared ligand {ligand} is not there.\n"
            "  Without it, the Vina-GPU binary dies with 'No valid ligands in "
            "the input directory' and an exit code 1 that says nothing.\n"
            "  Run the 'ligprep' stage first, or pass --ligand-pdbqt.")
    text = ligand.read_text(encoding="utf-8", errors="replace")
    check_gpu_ligand_size(text, ligand.name)   # F931
    types = glued_types(text)
    if not types:
        return
    raise PreflightError(
        f"the ligand {ligand.name} has a ring that Meeko OPENS so it can be "
        f"sampled, and AutoDock-Vina-GPU 2.1 does not know how to read it.\n"
        f"  Meeko marks the ends with glue atoms ({', '.join(types)}). It "
        f"happens to any NON-AROMATIC ring of 7 atoms or more\n"
        "  (its `min_ring_size`, default 7): a macrocycle is not needed, a "
        "benzodiazepine already qualifies. Vina CPU 1.2 understands them;\n"
        "  the GPU engine does not have them in its type table and aborts with "
        "'No valid ligands in the input directory'.\n"
        "  Recommended way out: --dock-engine vina-cpu (the default) for this "
        "ligand.\n"
        "  The other one, `mk_prepare_ligand.py --rigid_macrocycles`, CHANGES "
        "the protocol and is not equivalent: it freezes the ring in the only\n"
        "  conformer ETKDG generated (seed 42), so the result hangs off that "
        "conformation and is NOT comparable\n"
        "  with poses obtained with a flexible ring. If it is a real "
        "macrocycle, what is called for is docking an ensemble.")


def gpu_kernel_dir(binary: Path) -> Path:
    """Directory passed to --opencl_binary_path (and cwd of the run).

    It is the directory of the binary: that is where the Makefile leaves the
    Kernel*_Opt.bin.
    """
    d = Path(binary).resolve().parent
    missing = [k for k in GPU_KERNELS if not (d / k).is_file()]
    if missing:
        raise PreflightError(
            f"the binary {binary} is there, but the precompiled OpenCL "
            f"kernels are missing in {d}: {', '.join(missing)}.\n"
            "  Compile them once with 'make clean && make source' in that "
            "directory (it takes a while; it leaves the .bin),\n"
            "  and then 'make clean && make' for the version that reuses "
            "them.\n"
            "  (Vina-GPU-2.1 README, Linux section, steps 6 and 9.)")
    return d


def file_md5(path: Path) -> str:
    """md5 of a file (the one of the binary is recorded in state.json: the
    engine is part of the identity of the run)."""
    h = hashlib.md5()                                       # noqa: S324
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Early validation of the parameters against what the binary DOES accept       #
# --------------------------------------------------------------------------- #
def _box_limit(value) -> float:
    """Maximum edge declared with `--gpu-box-limit`, validated (F223).

    It is not a free number: they are the TWO ways of compiling the binary.
    Declaring 70 with a `-DSMALL_BOX` binary does not enlarge it, it makes
    molechestra let through a box the kernel cannot address (`kernel2.h:33-39`,
    `MAX_NUM_OF_GRID_MI/MJ/MK = 128`): an out-of-range write in an OpenCL
    kernel, which may return numbers instead of an error. What the binary does
    in that case was not tested, and that is precisely why it cannot be
    declared.
    """
    if value is None:
        return GPU_BOX_MAX_SMALL
    v = float(value)
    if not any(abs(v - x) < 1e-9 for x in GPU_BOX_LIMITS):
        raise PreflightError(
            f"--gpu-box-limit {v:g} is not a possible limit: the binary is "
            f"compiled with -DSMALL_BOX ({GPU_BOX_MAX_SMALL:.0f} A per axis) "
            f"or with -DLARGE_BOX ({GPU_BOX_MAX_LARGE:.0f} A), there is no "
            "other.\n"
            "  The flag does NOT enlarge anything: it only DECLARES how you "
            "compiled the binary. Declaring too much makes molechestra pass the "
            "kernel a box it cannot address\n"
            "  (OpenCL/inc/kernel2.h, MAX_NUM_OF_GRID_MI/MJ/MK = 128), and an "
            "out-of-range write in a kernel may return numbers instead of an "
            "error.\n"
            f"  Options: --gpu-box-limit {GPU_BOX_MAX_SMALL:.0f} (what the "
            f"upstream Makefile compiles), --gpu-box-limit "
            f"{GPU_BOX_MAX_LARGE:.0f} if you recompiled with -DLARGE_BOX, or "
            "--dock-engine vina-cpu (no box limit).")
    return v


def check_gpu_params(dp, box=None, box_limit: float | None = None) -> None:
    """Abort BEFORE touching the GPU if something Vina-GPU cannot give was
    asked for.

    The criterion is the one of the project: nothing silent. If somebody asks
    for vinardo or a different spacing, running all the same would mean
    returning a result that is not the one asked for.
    """
    # F223: the limit is ALWAYS validated, whether it was passed separately or
    # not, and an explicit 0 is no longer turned into 30 (`box_limit or ...`).
    limit = _box_limit(box_limit if box_limit is not None
                       else getattr(dp, "gpu_box_limit", None))
    if dp.sf != "vina":
        raise PreflightError(
            f"--sf {dp.sf} is impossible with --dock-engine vina-gpu: the "
            "AutoDock-Vina-GPU 2.1 binary has no '--scoring' option (only the "
            "standard vina function; see 'AutoDock-Vina-GPU-2-1 "
            "--help_advanced').\n"
            "  Options: --sf vina, or --dock-engine vina-cpu.")
    if abs(float(dp.spacing) - GPU_SPACING) > 1e-9:
        raise PreflightError(
            f"--spacing {dp.spacing} is impossible with --dock-engine "
            f"vina-gpu: the grid spacing is FIXED at {GPU_SPACING} A inside "
            "the binary (main.cpp, 'const fl granularity = 0.375').\n"
            f"  Options: --spacing {GPU_SPACING}, or --dock-engine vina-cpu.")
    if abs(float(dp.min_rmsd) - GPU_MIN_RMSD) > 1e-9:
        raise PreflightError(
            f"--min-rmsd {dp.min_rmsd} is impossible with --dock-engine "
            f"vina-gpu: it is FIXED at {GPU_MIN_RMSD} A inside the binary "
            "(main.cpp, 'par.mc.min_rmsd = 1.0').\n"
            f"  Options: --min-rmsd {GPU_MIN_RMSD}, or --dock-engine "
            "vina-cpu.")
    if int(dp.max_evals or 0) != 0:
        raise PreflightError(
            f"--max-evals {dp.max_evals} is impossible with --dock-engine "
            "vina-gpu: the binary has no such option. The effort is fixed with "
            "--gpu-search-depth (Monte Carlo iterations per lane).\n"
            "  Options: --max-evals 0, or --dock-engine vina-cpu.")
    if dp.gpu_thread < GPU_THREAD_MIN:
        # F223: the binary has a HARD floor and aborts on its own. Failing
        # inside the GPU, after preparing receptor and ligand, goes against the
        # invariant of aborting early and with instructions.
        raise PreflightError(
            f"--gpu-thread {dp.gpu_thread} is below the minimum of the "
            f"binary: AutoDock-Vina-GPU 2.1 aborts with 'thread must be at "
            f"least {GPU_THREAD_MIN}' (main.cpp).\n"
            f"  Options: --gpu-thread >= {GPU_THREAD_MIN} (the upstream "
            f"default is {GPU_DEFAULT_THREAD}; it recommends < "
            f"{GPU_THREAD_MAX}), or --dock-engine vina-cpu.")
    if dp.gpu_thread > GPU_THREAD_MAX:
        LOG.warning(
            "dock: --gpu-thread %d exceeds the ceiling recommended by the "
            "upstream (%d, README Limitation table): it may not fit in the "
            "memory of the GPU.", dp.gpu_thread, GPU_THREAD_MAX)
    if dp.gpu_search_depth < 0:
        raise PreflightError(
            "--gpu-search-depth cannot be negative (0 = heuristic of the "
            "binary itself, which is its default).")
    if box is not None:
        largest = max(float(b) for b in box)
        if largest > limit:
            raise PreflightError(
                f"[dock] the box of {largest:.0f} A per side does not fit in "
                f"AutoDock-Vina-GPU 2.1 compiled with "
                f"{'-DSMALL_BOX' if limit == GPU_BOX_MAX_SMALL else '-DLARGE_BOX'} "
                f"(limit {limit:.0f} A per axis; "
                "OpenCL/inc/kernel2.h: 'docking box size <= 30x30x30' / "
                "'<= 70x70x70').\n"
                "  Options:\n"
                "    * --dock-engine vina-cpu (it has no such limit);\n"
                f"    * recompile with -DLARGE_BOX (up to "
                f"{GPU_BOX_MAX_LARGE:.0f} A per axis) and declare it with "
                f"--gpu-box-limit {GPU_BOX_MAX_LARGE:.0f};\n"
                "    * shrink the box with --box (careful: the ligand has to "
                "fit with margin).")


# --------------------------------------------------------------------------- #
# Command line and persisted script                                            #
# --------------------------------------------------------------------------- #
def _num(x) -> str:
    """A float for the command line WITHOUT losing precision (F195).

    The CPU route passes the API the whole float; if the GPU one received the
    trimmed number it would be docking in another box. Measured in 1OWE:
    rounding the centre to 4 decimals moves the affinity from -8.628 to -8.580
    kcal/mol (n = 3 runs per point, spread 0.000 in each). `repr` of a python
    float is round-trip; the fallback avoids scientific notation, which the
    parser of the binary might not accept.
    """
    s = repr(float(x))
    if "e" in s or "E" in s or "inf" in s or "nan" in s:
        s = f"{float(x):.12f}"
    return s


def gpu_argv(binary: Path, kernel_dir: Path, receptor: str, ligand: str,
             center, box, dp, seed: int, out_pdbqt: Path) -> list[str]:
    """The exact argv of the binary. Kept apart so it can be tested without a
    GPU."""
    argv = [
        str(binary),
        "--receptor", str(receptor),
        "--ligand", str(ligand),
        "--center_x", _num(center[0]),
        "--center_y", _num(center[1]),
        "--center_z", _num(center[2]),
        "--size_x", _num(box[0]),
        "--size_y", _num(box[1]),
        "--size_z", _num(box[2]),
        "--thread", str(int(dp.gpu_thread)),
        "--num_modes", str(int(dp.n_poses)),
        "--energy_range", _num(dp.energy_range),
        "--seed", str(int(seed)),
        "--opencl_binary_path", str(kernel_dir),
        "--out", str(out_pdbqt),
    ]
    if int(dp.gpu_search_depth) > 0:
        argv += ["--search_depth", str(int(dp.gpu_search_depth))]
    return argv


def gpu_script(argv: list[str], kernel_dir: Path,
               rss_report: Path | None = None) -> str:
    """Text of the .sh that is persisted in <work>/scripts/ (invariant of the
    project: every subprocess leaves its reproducible script).

    The `ulimit` and the `cd` are not decorative: without 8 MB of stack the
    binary blows up, and it runs with cwd in the directory of the kernels (it
    is what the upstream itself does in its examples).

    With `rss_report` the invocation runs under GNU `time -v`, which leaves in
    that file the peak resident size of THAT invocation (F961). It is in the
    persisted script on purpose: the measurement is part of the command that
    was run, so re-running the .sh by hand measures the same thing.
    """
    import shlex

    # each option with its value on the same line: the .sh stays readable and
    # can be copied and pasted to reproduce the run by hand
    pairs: list[str] = []
    rest = list(argv[1:])
    while rest:
        a = rest.pop(0)
        if a.startswith("--") and rest and not rest[0].startswith("--"):
            pairs.append(f"{a} {shlex.quote(rest.pop(0))}")
        else:
            pairs.append(shlex.quote(a))
    quoted = " \\\n    ".join(pairs)
    head = shlex.quote(argv[0])
    note = ""
    if rss_report is not None:
        # F961: the peak of THIS invocation and of no other process
        note = ("# The peak memory of this invocation is measured here, and "
                "not from\n# the parent process: getrusage(RUSAGE_CHILDREN) "
                "is a maximum over every\n# child already waited for and it "
                "never goes down.\n")
        head = f"{GNU_TIME} -v -o {shlex.quote(str(rss_report))} {head}"
    return (
        "# AutoDock-Vina-GPU 2.1 (DeltaGroupNJUPT, Apache-2.0).\n"
        "# The upstream README asks for at least 8 MB of stack on Linux.\n"
        f"{note}"
        f"ulimit -s {GPU_STACK_KB} || echo 'warning: could not raise the "
        "stack' >&2\n"
        f"cd {shlex.quote(str(kernel_dir))}\n"
        f"{head} \\\n    {quoted}\n")


# --------------------------------------------------------------------------- #
# Output                                                                       #
# --------------------------------------------------------------------------- #
def parse_affinities(pdbqt_text: str) -> list[float]:
    """Affinities (kcal/mol) of a multi-model pdbqt, in file order.

    Vina itself writes them as 'REMARK VINA RESULT:  <affinity> <rmsd_lb>
    <rmsd_ub>'. CAREFUL (F193): AutoDock-Vina-GPU 2.1 prints them with ONE
    decimal (main/main.cpp, vina_remark(): `setprecision(1)`), against the three
    of Vina CPU 1.2.7. Whatever is there is parsed; the loss of precision is the
    engine's.
    """
    out: list[float] = []
    for line in pdbqt_text.splitlines():
        if not line.startswith("REMARK VINA RESULT"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            out.append(float(parts[3]))
        except ValueError:
            continue
    return out


def affinity_decimals(pdbqt_text: str) -> int:
    """How many decimals the affinity of the first REMARK carries (F193: with a
    single one a spread of hundredths between runs cannot be measured)."""
    for line in pdbqt_text.splitlines():
        if line.startswith("REMARK VINA RESULT"):
            parts = line.split()
            if len(parts) >= 4 and "." in parts[3]:
                return len(parts[3].split(".")[1])
            return 0
    return 0


# --------------------------------------------------------------------------- #
# The run                                                                      #
# --------------------------------------------------------------------------- #
#: F290: what the binary prints when the OpenCL ICD loader it picked up finds
#: no vendor at all. It is a set-up problem, never transient: not retried.
GPU_NO_PLATFORM_ERROR = "CL_PLATFORM_NOT_FOUND_KHR"


def gpu_no_platform_hint() -> str:
    """F290: why the binary sees no OpenCL platform inside the conda env.

    Measured on the GPU station (2026-11-23): the activate.d of ambertools-dac sets
    LD_LIBRARY_PATH=$CONDA_PREFIX/lib, so the binary loads the ocl-icd of
    conda, which reads ONLY $CONDA_PREFIX/etc/OpenCL/vendors. The package
    ocl-icd-system normally leaves there a symlink to /etc/OpenCL/vendors (it
    was there on the lab server); where it is missing, the driver's ICD is invisible.
    """
    prefix = os.environ.get("CONDA_PREFIX") or "$CONDA_PREFIX"
    return (
        f"\n  This is F290: the OpenCL loader found NO platform "
        f"({GPU_NO_PLATFORM_ERROR}). The GPU is not the problem.\n"
        "  Inside the conda env the binary loads conda's ocl-icd, which only "
        f"reads {prefix}/etc/OpenCL/vendors.\n"
        "  Check that directory: it should hold a link 'ocl-icd-system' -> "
        "/etc/OpenCL/vendors (package ocl-icd-system).\n"
        "  Fix it with: ln -s /etc/OpenCL/vendors "
        f"{prefix}/etc/OpenCL/vendors/ocl-icd-system\n"
        "  or, for this shell only: export "
        "OCL_ICD_VENDORS=/etc/OpenCL/vendors")


def opencl_lib_for(binary: Path) -> str:
    """Which libOpenCL the binary will load in THIS environment.

    `ldd` resolves it the way the run will (it honours LD_LIBRARY_PATH, which
    is exactly what puts conda's loader in front: F290). Without ldd, the
    soname, which is what the dynamic loader would look up anyway.
    """
    import subprocess
    try:
        out = subprocess.run(["ldd", str(binary)], capture_output=True,  # noqa: S603,S607
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return "libOpenCL.so.1"
    for line in out.splitlines():
        if "libOpenCL.so" in line and "=>" in line:
            target = line.split("=>", 1)[1].strip().split(" (")[0].strip()
            if target and target != "not found":
                return target
    return "libOpenCL.so.1"


def opencl_vendors_dir(lib: str) -> Path:
    """The folder of .icd files that loader reads (ocl-icd): OCL_ICD_VENDORS
    if set; conda's own folder if the loader is conda's; else the system's."""
    env = os.environ.get("OCL_ICD_VENDORS")
    if env:
        return Path(env)
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        try:
            Path(lib).resolve().relative_to(Path(prefix).resolve())
            return Path(prefix) / "etc" / "OpenCL" / "vendors"
        except ValueError:
            pass
    return Path("/etc/OpenCL/vendors")


def count_icd_files(vendors: Path) -> int:
    """.icd files the loader can reach: in the folder itself or one level
    down (the 'ocl-icd-system' link of conda is a folder link)."""
    if vendors.is_file():
        return 1 if vendors.suffix == ".icd" else 0
    if not vendors.is_dir():
        return 0
    return len(list(vendors.glob("*.icd"))) + len(list(vendors.glob("*/*.icd")))


def count_opencl_platforms(lib: str) -> int:
    """Ask that very loader how many platforms it sees (clGetPlatformIDs).
    CL_PLATFORM_NOT_FOUND_KHR (-1001) is 0 platforms, not an error."""
    import ctypes
    cl = ctypes.CDLL(lib)
    n = ctypes.c_uint(0)
    err = cl.clGetPlatformIDs(0, None, ctypes.byref(n))
    if err == -1001:
        return 0
    if err != 0:
        raise OSError(f"clGetPlatformIDs returned {err}")
    return int(n.value)


def gpu_opencl_report(binary: Path | None = None) -> tuple[bool, str] | None:
    """For `molechestra doctor` (F290): would the Vina-GPU binary see an OpenCL
    platform if it ran now, in this environment?

    None when there is no binary configured: the GPU engine is optional and
    then there is nothing to say. Otherwise (ok, text).
    """
    if binary is None:
        try:
            binary = find_gpu_binary()
        except PreflightError:
            return None
    lib = opencl_lib_for(binary)
    vendors = opencl_vendors_dir(lib)
    n_icd = count_icd_files(vendors)
    try:
        n_plat: int | None = count_opencl_platforms(lib)
        why = ""
    except OSError as e:
        n_plat, why = None, str(e)
    if n_plat:
        return True, (f"Vina-GPU (optional)     : [ok] {binary} sees {n_plat} "
                      f"OpenCL platform(s) (loader {lib})")
    head = (f"Vina-GPU (optional)     : [!!] {binary} would see NO OpenCL "
            f"platform and die with {GPU_NO_PLATFORM_ERROR} (F290)")
    detail = [f"  loader {lib} reads {vendors}: {n_icd} .icd file(s)"]
    if why:
        detail.append(f"  ({why})")
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix and vendors == Path(prefix) / "etc" / "OpenCL" / "vendors":
        detail += [
            "  Fix (once, for this env): ln -s /etc/OpenCL/vendors "
            f"{vendors}/ocl-icd-system",
            "  or, for this shell only:  export "
            "OCL_ICD_VENDORS=/etc/OpenCL/vendors"]
    else:
        detail.append("  Check that the NVIDIA driver installed its .icd in "
                      f"{vendors} (or point OCL_ICD_VENDORS at the folder "
                      "that has it).")
    return False, "\n".join([head, *detail])


# --------------------------------------------------------------------------- #
# F292: one invocation of the binary per GPU at a time                         #
# --------------------------------------------------------------------------- #
#: Where the lock files live. /tmp and NOT $XDG_RUNTIME_DIR or $TMPDIR: those
#: are per user, and the lock has to be seen by the molechestra processes of EVERY
#: user of the machine (the GPU is shared). Overridable for clusters whose
#: /tmp is per job.
GPU_LOCK_DIR_ENV = "MOLECHESTRA_GPU_LOCK_DIR"
GPU_LOCK_DIR_DEFAULT = "/tmp"

#: How long to wait for the turn before aborting (seconds). CHOSEN, not
#: derived: it is a guard against a lock held forever (a hung process), not a
#: scheduling parameter. The longest single invocation measured is 7.71 s
#: (the lab server, 2026-11-19, the larger system of the Vina-GPU measurement), so one
#: hour is several hundred invocations queued ahead. Overridable.
GPU_LOCK_TIMEOUT_ENV = "MOLECHESTRA_GPU_LOCK_TIMEOUT"
GPU_LOCK_TIMEOUT_DEFAULT = 3600.0

#: how often to try the lock again while waiting (seconds)
GPU_LOCK_POLL = 0.5


def gpu_lock_key() -> str:
    """Name of the GPU the binary will use, for the lock file.

    The binary always takes the FIRST device of the platform
    (`lib/main_procedure_cl.cpp`: `SetupContext(..., 1, ...)` and
    `devices[0]`), and NVIDIA's OpenCL honours CUDA_VISIBLE_DEVICES, so the
    physical card is the first entry of that variable, or GPU 0 without it.
    """
    cvd = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
    key = cvd or "0"
    return "gpu" + re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def gpu_lock_path() -> Path:
    d = getenv(GPU_LOCK_DIR_ENV) or GPU_LOCK_DIR_DEFAULT
    return Path(d) / f"molechestra-vinagpu-{gpu_lock_key()}.lock"


def gpu_lock_timeout() -> float:
    raw = getenv(GPU_LOCK_TIMEOUT_ENV)
    if not raw:
        return GPU_LOCK_TIMEOUT_DEFAULT
    try:
        val = float(raw)
    except ValueError:
        raise PreflightError(
            f"{GPU_LOCK_TIMEOUT_ENV}={raw!r} is not a number of seconds.")
    if val <= 0:
        raise PreflightError(
            f"{GPU_LOCK_TIMEOUT_ENV}={raw!r}: it has to be > 0 seconds.")
    return val


def _open_lock_file(path: Path) -> int:
    """A read-only descriptor of the lock file, created if needed.

    flock() works on a read-only descriptor, which matters: the file may
    belong to another user. And with fs.protected_regular (Ubuntu: 2) an
    O_CREAT on another user's file in a sticky /tmp is refused, so it is
    opened WITHOUT O_CREAT first and only created when it does not exist.
    """
    try:
        return os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        pass
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o666)
    except FileExistsError:                 # another process won the race
        return os.open(path, os.O_RDONLY)
    try:
        os.fchmod(fd, 0o666)                # not limited by this user's umask
    except (OSError, AttributeError):       # pragma: no cover - best effort
        pass
    return fd


class gpu_device_lock:  # noqa: N801 - used as a context manager, like open()
    """Hold the GPU while the binary runs (F292).

    Measured on the GPU station (F194): of k invocations started together on one GPU
    exactly one survives; the others die with CL_OUT_OF_HOST_MEMORY. Retrying
    with a fixed pause only re-synchronises them. So every invocation waits
    for its turn on an exclusive flock() of one file per GPU; it is released
    when the binary ends (or when the process dies: the kernel drops it).

    Waiting is announced (INFO, with how long it took); a lock held longer
    than the timeout aborts with a message. Without fcntl (Windows) there is no
    Vina-GPU binary to protect: it does nothing.
    """

    def __init__(self, path: Path | None = None,
                 timeout: float | None = None):
        self.path = Path(path) if path else gpu_lock_path()
        self.timeout = gpu_lock_timeout() if timeout is None else timeout
        self.fd: int | None = None
        self.waited = 0.0

    def __enter__(self):
        try:
            import fcntl
        except ImportError:                 # pragma: no cover - Windows
            LOG.debug("dock: no fcntl here, the GPU lock (F292) is skipped")
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = _open_lock_file(self.path)
        t0 = time.monotonic()
        announced = False
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                pass
            waited = time.monotonic() - t0
            if not announced:
                LOG.info("dock: the GPU is busy with another Vina-GPU run "
                         "(lock %s, F292); waiting for the turn.", self.path)
                announced = True
            if waited >= self.timeout:
                os.close(self.fd)
                self.fd = None
                # PreflightError and not StageError: it must abort the stage,
                # not count as one failed run and make the next one wait again
                raise PreflightError(
                    f"[dock] waited {waited:.0f} s for the GPU and it is still "
                    f"taken (lock {self.path}, F292).\n"
                    "  Another Vina-GPU docking is holding it. If nothing is "
                    "running, a process may be hung: look for it with\n"
                    f"    fuser -v {self.path}\n"
                    f"  The wait limit is {GPU_LOCK_TIMEOUT_ENV} (now "
                    f"{self.timeout:.0f} s).")
            time.sleep(GPU_LOCK_POLL)
        self.waited = time.monotonic() - t0
        if announced:
            LOG.info("dock: got the GPU after waiting %.1f s (F292).",
                     self.waited)
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            try:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None
        return False


def gpu_failure_is_retryable(error_text: str) -> bool:
    """Whether a failure of the binary is the EXACT one of F194.

    Anything else is a real failure and keeps failing as it did before: a
    missing kernel, a box over the limit, a boost that does not load, exit code
    127. Only the OpenCL error that happens before the search starts is
    retried.
    """
    text = error_text or ""
    return any(e in text for e in GPU_RETRY_ERRORS)


#: how many attempts the last `dock_one_gpu` needed (1 = no retry; 0 = it
#: failed in a check before the binary was invoked). It is
#: read by `s05_dock` so that a retry ends up in the RECORD and not only in
#: the console: the invariant of F194 is that what happens gets written down.
LAST_GPU_ATTEMPTS = 1

#: F928: did the poses of the last `dock_one_gpu` come from a GROUPED
#: invocation (`gpuscreen`, one process per batch of ligands) instead of from
#: a process of this ligand's own? `s05_dock` writes it into the record: with
#: a shared random stream (F929) it is part of how the result was obtained.
LAST_GPU_BATCHED = False


def run_gpu_with_retry(script: str, *, name: str, work: Path, seed: int,
                       wrote, clear=None, on_attempt=None) -> int:
    """Run the binary with the lock of F292 and the bounded retry of F194.

    Shared by the single docking (`dock_one_gpu`) and by the grouped one of a
    screening (`gpuscreen`): the retry policy is ONE decision of the project
    and it is written down once. `wrote()` answers whether the invocation left
    output (what F194 retries is a death BEFORE computing, never one that left
    something behind), and `clear()` wipes the leftovers of the attempt that
    fell (the binary does not warn when it could not write).

    Returns the number of attempts it took. It raises the `StageError` of the
    last attempt, unchanged: it is the caller who knows how to explain it.
    `on_attempt(attempt)` is called BEFORE each attempt, so that a caller that
    counts them (F194: the record has to say how many there were) also has the
    number when the last attempt fails and nothing is returned at all.
    """
    from .shell import run_script

    for attempt in range(1, GPU_RETRY_ATTEMPTS + 1):
        if on_attempt is not None:
            on_attempt(attempt)
        if clear is not None:
            clear()
        try:
            # F292: one invocation per GPU at a time, across every molechestra
            # process of the machine (F194: of k simultaneous, one survives)
            with gpu_device_lock():
                run_script(script, stage="dock", work=Path(work), name=name,
                           tag="vina-gpu")
            return attempt
        except StageError as e:
            if (attempt < GPU_RETRY_ATTEMPTS and not wrote()
                    and gpu_failure_is_retryable(str(e))):
                # F194: the driver killed the binary before the search; the
                # seed is fixed, so the retry is the SAME run, not another
                # sample. It is said out loud, never swallowed.
                LOG.warning(
                    "dock: AutoDock-Vina-GPU 2.1 died with %s without writing "
                    "anything (F194: cause still unknown). Attempt %d of %d; "
                    "waiting %.0f s and running the SAME command again (seed "
                    "%d is fixed, so the result does not change).",
                    GPU_RETRY_ERRORS[0], attempt, GPU_RETRY_ATTEMPTS,
                    GPU_RETRY_PAUSE, int(seed))
                time.sleep(GPU_RETRY_PAUSE)
                continue
            raise
    raise AssertionError("unreachable")      # pragma: no cover


def dock_one_gpu(receptor: str, ligand: str, center, box, dp, seed: int,
                 out_pdbqt: Path, work: Path,
                 reuse_batch: bool = False) -> list[float]:
    """A complete docking with AutoDock-Vina-GPU 2.1.

    It returns the affinities, just like the CPU route, so that `s05_dock` does
    not have to know which one ran.

    `reuse_batch` says whether the poses a GROUPED invocation (`--gpu-screen`,
    F928) may have left are acceptable as THIS run's answer. It is False by
    default and `s05_dock` only turns it on when the run asked for
    `--gpu-screen` and did not ask for `--force` (F960): the lookup used to be
    unconditional, so it reached GPU runs that never asked for the grouped
    pass, and `--force` -- which only acts in `pipeline.should_skip` -- got
    the old file back instead of re-docking.
    """
    global LAST_GPU_ATTEMPTS, LAST_GPU_BATCHED
    # F291: reset BEFORE the checks. If one of them fails, the binary was not
    # invoked (0 attempts); without this the counter kept the previous run's
    # value and s05_dock wrote it into this run's record.
    LAST_GPU_ATTEMPTS = 0
    LAST_GPU_BATCHED = False

    binary = Path(dp.gpu_bin) if dp.gpu_bin else find_gpu_binary()
    kernel_dir = gpu_kernel_dir(binary)
    check_gpu_params(dp, box, getattr(dp, "gpu_box_limit", None))
    check_gpu_ligand(ligand)       # F233: a macrocycle the engine cannot read

    out_pdbqt = Path(out_pdbqt)

    # F928: a screening may have docked this ligand already, inside a GROUPED
    # invocation (one process for a whole batch). The entry is only taken if
    # this run ASKED for the grouped pass (F960) and if the receptor, the
    # centre, the box, every parameter, the binary, the compiled kernels, the
    # seed, the LIGAND and the composition of the batch are the ones this run
    # is asking about: a leftover file never passes for a result.
    entry = None
    if reuse_batch:
        from . import gpuscreen
        entry = gpuscreen.lookup(
            out_pdbqt, seed,
            gpuscreen.batch_key(receptor, center, box, dp, binary), ligand)
    if entry is not None:
        LAST_GPU_ATTEMPTS, LAST_GPU_BATCHED = 1, True
        LOG.info(
            "dock: %s comes from a grouped invocation of %d ligand(s) "
            "(F928: --ligand_directory). Script: %s | manifest: %s. The "
            "random stream is shared inside a batch (F929), so the pose is "
            "not bit-identical to the one of this ligand docked alone with "
            "the same seed.", out_pdbqt.name, entry.get("batch_size", 0),
            entry.get("script", "?"), entry.get("manifest", "?"))
        return _affinities_of(out_pdbqt)

    argv = gpu_argv(binary, kernel_dir, receptor, ligand, center, box, dp,
                    seed, out_pdbqt)
    name = f"dock_gpu_{out_pdbqt.stem}"
    script = gpu_script(argv, kernel_dir)

    def _wrote() -> bool:
        return out_pdbqt.exists() and out_pdbqt.stat().st_size > 0

    def _clear() -> None:
        if out_pdbqt.exists():
            # the binary does not warn if it could not write: an old pdbqt
            # would be read as if it were the new one (the same gotcha as
            # parmed/ante-MMPBSA). It is cleared before EVERY attempt.
            out_pdbqt.unlink()

    def _note(attempt: int) -> None:
        # F194/F291: the counter has to hold the attempts REALLY made, also
        # when the last one fails. `run_gpu_with_retry` raises then and its
        # return value is never assigned, so the number is taken attempt by
        # attempt and not from the return.
        global LAST_GPU_ATTEMPTS
        LAST_GPU_ATTEMPTS = attempt

    LAST_GPU_ATTEMPTS = 1
    try:
        run_gpu_with_retry(
            script, name=name, work=Path(work), seed=seed,
            wrote=_wrote, clear=_clear, on_attempt=_note)
    except StageError as e:
        extra = ""
        if gpu_failure_is_retryable(str(e)):
            extra = (
                f"\n  This is F194: the binary died with "
                f"{GPU_RETRY_ERRORS[0]} before computing anything, and it "
                f"kept doing it in the {GPU_RETRY_ATTEMPTS} attempts "
                "molechestra makes.\n"
                "  Measured trigger (F194, on a GPU station with an RTX "
                "5080, 2026-11-23): two invocations of the binary that "
                "START AT THE SAME TIME on the same GPU do not coexist; of "
                "k simultaneous ones exactly one survives. Run ONE GPU "
                "docking at a time per GPU.\n"
                "  That is a SUFFICIENT trigger, not the whole story: the "
                "error also showed up in sequential runs on another "
                "machine. Ruled out: host RAM, the stack, --gpu-thread and "
                "molechestra itself. The mechanism is still unknown.\n"
                "  Meanwhile: --dock-engine vina-cpu (the default), or run "
                "the persisted script by hand once the GPU is free.")
        elif GPU_NO_PLATFORM_ERROR in str(e):
            extra = gpu_no_platform_hint()
        raise StageError(
            f"{e}\n"
            f"  Centre={[round(float(c), 3) for c in center]} "
            f"box={list(box)}.\n"
            "  Typical causes with the GPU engine: the box passes the "
            "limit of the binary (SMALL_BOX = 30 A per axis),\n"
            "  the OpenCL kernels are not where --opencl_binary_path says, "
            "there is not enough stack (ulimit -s 8192),\n"
            "  or the boost library is not in LD_LIBRARY_PATH."
            f"{extra}\n"
            f"  The exact script was left in "
            f"{Path(work) / 'scripts' / (name + '.sh')}"
        ) from e

    if not out_pdbqt.exists() or out_pdbqt.stat().st_size == 0:
        raise StageError(
            f"[dock] AutoDock-Vina-GPU 2.1 finished successfully but did not "
            f"write {out_pdbqt.name}.")
    return _affinities_of(out_pdbqt)


def _affinities_of(out_pdbqt: Path) -> list[float]:
    """Affinities of a pdbqt the GPU engine wrote, with the F193 warning.

    It is shared by the single docking and by the one that comes from a
    grouped invocation (F928): where the poses came from must not change how
    they are read."""
    text = Path(out_pdbqt).read_text(encoding="utf-8", errors="replace")
    affinities = parse_affinities(text)
    if not affinities:
        raise StageError(
            f"[dock] {Path(out_pdbqt).name} has no 'REMARK VINA RESULT' line "
            "at all: the binary produced no poses in this box.")
    dec = affinity_decimals(text)
    if dec <= 1:
        LOG.warning(
            "dock: the affinities of this binary come with %d decimal(s) "
            "(F193). AutoDock-Vina-GPU 2.1 prints the REMARK with "
            "setprecision(1), so the spread between runs is measured down to "
            "0.1 kcal/mol and no finer.", dec)
    return affinities


def engine_label(engine: str, dp=None) -> str:
    """How the engine is named in dock_energies.json (methods section)."""
    if engine == "vina-gpu":
        extra = ""
        if dp is not None:
            sd = (f"search_depth {dp.gpu_search_depth}"
                  if int(dp.gpu_search_depth) > 0 else "search_depth heuristic")
            extra = f", thread {dp.gpu_thread}, {sd}"
        return f"AutoDock-Vina-GPU 2.1 (OpenCL binary{extra})"
    from .s05_dock import _vina_version
    return f"AutoDock Vina {_vina_version()} (python API)"
