"""gpuscreen.py - ONE invocation of the GPU binary per BATCH of ligands
(F928-F931): massive screening with `--dock-engine vina-gpu`.

THE PROBLEM
-----------
`molechestra batch --smiles-file library.smi` prepares and docks one substrate
at a time, and with the GPU engine that means ONE process of
AutoDock-Vina-GPU 2.1 per ligand. Each of those processes:

  * takes ~11 450 MiB of the GPU (measured, F194 point 4: RTX 5080, SMALL_BOX,
    `nvidia-smi` every 100 ms; it does NOT depend on `--thread`), so two of
    them never coexist on the same card: of k simultaneous ones exactly one
    survives (F194) and molechestra serialises them with a file lock (F292);
  * rebuilds the affinity grids of the receptor from scratch ("Analyzing the
    binding site" + kernel1), which is per RECEPTOR, not per ligand;
  * pays the OpenCL context and the kernel load again.

For a library of thousands of ligands against ONE receptor and ONE box all of
that is paid N times for no reason.

WHAT THE BINARY ALREADY OFFERS (DOCUMENTED upstream)
----------------------------------------------------
Vina-GPU-2.1 README, "Usage" table, verbatim:

    |--ligand_directory| this path specifies the directory of all the input
     ligands(in .pdbqt format) | no default
    |--output_directory| this path specifies the directory of the output
     ligands | no default

and `main/main.cpp` prints "Using virtual sreening mode" [sic] when
`--ligand_directory` is given without `--ligand` (the two are mutually
exclusive: "Can not define ligand and ligand_directory at the same time").

READ IN THE SOURCE (`lib/main_procedure_cl.cpp`, `main/main.cpp`), because the
upstream documents none of it:

  * the receptor-side buffers (`pa_gpu`, `pre_gpu`, `gb_gpu`, `ar_gpu`,
    `grids_gpu`, `needed_gpu`) and the grids are built ONCE, before the ligand
    loop, and reused for every ligand of the directory;
  * the per-ligand device buffers (`ric_gpus`, `m_gpus`, `random_maps_gpus`,
    `result_coords_gpus`, `result_gpus`) are created AND released
    (`clReleaseMemObject`) inside the loop -> the GPU memory of the process
    does NOT grow with the number of ligands;
  * `cache c(..., atom_type::XS)` and `needed` cover ALL the XS atom types,
    not the types of the first ligand: the grids are not biased by whoever
    happens to be first. The only use of `ms[0]` is `szv_grid ig(ms[0], ...)`,
    which is built from `grid_atoms`, i.e. the RECEPTOR -> it is the same for
    every ligand **as long as the receptor is the same**, which is exactly
    what this module checks before grouping anything;
  * `main.cpp` parses EVERY ligand of the directory into `ms` before docking
    anything, with `parse_bundle(rigid, flex, ligand)`, which appends the
    receptor to each model, and `main_procedure` then builds one `non_cache`
    and one `output_container` per ligand -> the HOST memory does grow with
    the number of ligands in the directory (F930);
  * the poses are written at the very END of `main_procedure`, after all the
    ligands have been docked: if the process dies, the whole directory is
    lost (upstream issue #75, "results only appear to be written to the disk
    at the very end of the execution", open and unanswered).

Those last two points are why molechestra does NOT hand it the whole library:
it splits it into batches of bounded size (`--gpu-batch-size`,
`--gpu-mem-limit`) and invokes the binary once per batch. A batch that dies
costs one batch, not the campaign. It is also what the community does with
this binary (upstream issue #26 and the PyVina wrapper split the library into
directories), and the shape of what Uni-Dock does inside its own process
(`--max_gpu_memory`, batch built while the predicted peak fits in
min(host RAM, free VRAM)).

WHAT CHANGES SCIENTIFICALLY, STATED OUT LOUD (F929)
----------------------------------------------------
`lib/main_procedure_cl.cpp` creates ONE random generator for the whole
invocation (`rng generator(static_cast<rng::result_type>(seed));`, before the
ligand loop) and every ligand consumes it in turn (`random_int`, `random_fl`
and `random_inside_sphere` for the random maps, `tmp.c.randomize(...)` for the
`--thread` initial conformations). So the random stream a ligand gets depends
on how many ligands came BEFORE it in the same invocation: the pose of a
ligand docked inside a batch is NOT bit-identical to the pose of the same
ligand docked alone with the same `--seed`.

It is not a different protocol and it is not a bug: it is the same search with
another draw of the same distribution. The size of that spread was measured ON
ONE SYSTEM AND ONE LIGAND (1OWE, 22 heavy atoms, top-1 pose, changing only the
seed, n = 12: -8.605 +/- 0.020 kcal/mol, range 0.072; F193, and the campaign
file `resultados/analisis_completo.txt` of the Vina-GPU working copy on the
lab server, first block, `AutoDock-Vina-GPU-2.1 / auto`). Carrying that number
over to a library of ligands of up to 129 atoms and 47 torsions is an
EXTRAPOLATION, not a measurement: a bigger search space has more room to end
up somewhere else.

Nor can the other half be claimed: a batched run is NOT reproducible bit by
bit even with the same batch composition. The order the binary reads the
directory in is the one `std::experimental::filesystem::directory_iterator`
gives, which the standard does not specify, so molechestra cannot impose it;
the same composition can be consumed in another order and the random stream
each ligand gets changes with it. What molechestra does is RECORD what it
handed over (the manifest of every batch: position -> ligand, md5) and key the
index on it, so a result can be attributed; it claims nothing more. Docking
was already declared non-portable between machines (F237).

WHAT IS NOT RE-IMPLEMENTED HERE
-------------------------------
Nothing of what the `dock` stage does. This module only PRE-COMPUTES the pose
files of each system at the exact paths `s05_dock` is going to ask for, plus
an index; `dockengines.dock_one_gpu` finds them and skips the invocation.
Convergence, records, `dock_energies.json`, `dock_candidates.json` and
`state.json` keep being written by `s05_dock`, which stays the single source
of truth.

WHEN A PRE-COMPUTED POSE IS ACCEPTED AS A RESULT (F960)
--------------------------------------------------------
Only when the run asked for `--gpu-screen` (reuse is opt-in, like the flag
that produced it), only when it did NOT ask for `--force`, and only when every
part of the identity matches: receptor, centre, box, parameters, binary, the
compiled kernels, the seed, THE LIGAND (md5 of the very `lig.pdbqt` being
docked) and the COMPOSITION of the batch it came out of, re-read from the
manifest on disk. Without the last two a ligand re-prepared from another
SMILES, at another pH or in another tautomer got the poses of the molecule
that used to be there, which is the opposite of what this module is for.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import STAGES
from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")

#: name of the index this module leaves in each system's work dir
INDEX_NAME = "dock_gpu_batch.json"

#: the last stage of the preparation pass: the one right before `dock`. Taken
#: from STAGES and not written by hand (F968: the docs said 'ligprep' for
#: months while the code already stopped at 'recprep', which is what builds
#: receptor.pdbqt).
PREP_LAST = STAGES[STAGES.index("dock") - 1]

#: where each invocation leaves the report of its own peak memory (F961)
RSS_REPORT = "peak_rss.txt"

#: ligands per invocation when nothing else decides (`--gpu-batch-size 0` and
#: no memory measurement yet). It is a CHOSEN number, not a measured one: the
#: host footprint per ligand of the binary has never been measured here (F930
#: carries the measurement plan). It is chosen small enough that losing a
#: batch to a crash (upstream issue #75: everything is written at the end)
#: costs seconds of GPU, and large enough that the fixed cost of the process
#: (OpenCL context + grids of the receptor) is amortised over hundreds of
#: ligands.
BATCH_SIZE_DEFAULT = 200

#: how the staged ligands are named inside the batch directory. They are
#: renamed on purpose: the binary builds the output name as
#: `path.substr(0, path.find(".pdbqt")) + "_out.pdbqt"` (main.cpp), with
#: `find`, i.e. the FIRST occurrence, so a name carrying ".pdbqt" twice (or a
#: directory with ".pdbqt" in it) would be cut in the middle.
STAGED_FMT = "l{:06d}.pdbqt"

#: what the binary appends to the stem of each input to name its output
#: (main.cpp: `+ "_out.pdbqt"`).
OUT_SUFFIX = "_out.pdbqt"


# --------------------------------------------------------------------------- #
# Memory of the machine                                                        #
# --------------------------------------------------------------------------- #
def host_available_mib() -> int | None:
    """MiB of host RAM the KERNEL says are available (`MemAvailable` of
    /proc/meminfo), or None where there is no /proc (Windows, macOS).

    `MemAvailable` and not `MemFree` on purpose: it is the kernel's own
    estimate of what can be handed to a new process without swapping, which is
    the question here. It is READ, never estimated. (Uni-Dock does the same
    thing from the other side: `sysconf(_SC_PHYS_PAGES)` * 0.95 as the host
    ceiling of its batch, `unidock/src/main/main.cpp`.)"""
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 3 and parts[2].lower() == "kb":
                return int(parts[1]) // 1024
    return None


def rss_probe(bdir: Path) -> Path | None:
    """Where THIS invocation is going to report its own peak memory, or None
    if this machine cannot measure it in isolation (F961).

    The peak has to be the one of the invocation and of nothing else, because
    it is what the batch is sized by. `resource.getrusage(RUSAGE_CHILDREN)`
    does NOT answer that question and was the bug: its `ru_maxrss` is the
    maximum over EVERY child this process has already waited for and it never
    goes down, so after a 400 MiB child a later 10 MiB child still reports
    408 MiB (measured by the review of 2026-12-30 on the lab server). In
    `batch --gpu-screen`
    the children of the preparation pass are antechamber, sqm, **Psi4** (RESP
    is the default), tleap and obabel, all of them heavier than the docking,
    so the number would have been theirs. A delta `after - before` does not
    rescue it either: a maximum is not an accumulator.

    So the invocation is asked directly: GNU `time -v` writes `Maximum
    resident set size (kbytes)` of the ONE command it ran. It is an external
    measurement of that process tree alone, it is in the persisted .sh (so the
    run can be reproduced by hand) and it needs no bookkeeping here.
    None (and no number, and no WORD 'measured') where GNU time is not
    available: Windows, macOS, or a Linux without the `time` package."""
    from . import dockengines

    if not sys.platform.startswith("linux"):
        return None
    if not Path(dockengines.GNU_TIME).is_file():
        return None
    return Path(bdir) / RSS_REPORT


def _gnu_time_name() -> str:
    from . import dockengines

    return dockengines.GNU_TIME


def peak_rss_mib(report) -> int | None:
    """MiB of the `Maximum resident set size (kbytes)` line GNU time left for
    that invocation, or None if there is no such line (the file is not there,
    or /usr/bin/time was not GNU time after all)."""
    try:
        text = Path(report).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if "Maximum resident set size" in line:
            try:
                return int(line.rsplit(":", 1)[1].strip()) // 1024
            except (IndexError, ValueError):            # pragma: no cover
                return None
    return None


# --------------------------------------------------------------------------- #
# What a screening is made of                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    """One ligand of the screening: where it comes from and where its poses
    have to end up so that the `dock` stage finds them."""
    name: str
    work: Path                       #: the system's directory
    ligand: Path                     #: lig.pdbqt of that system
    outputs: dict = field(default_factory=dict)      #: seed -> pose file


@dataclass
class Plan:
    jobs: list
    receptor: Path
    center: list
    box: list
    seeds: list
    dp: object
    root: Path                       #: where the batch directories are made
    batch_size: int
    mem_limit_mib: int | None
    mem_limit_explicit: bool = False
    #: (name, why) of the ligands left OUT of the grouped docking (F962)
    skipped: list = field(default_factory=list)


def wanted(args) -> bool:
    """Was the grouped docking asked for (`--gpu-screen`)?

    It is opt-in: it changes the random draw each ligand gets (F929), and the
    console always wins (PROJECT §2)."""
    return bool(getattr(args, "gpu_screen", False))


# --------------------------------------------------------------------------- #
# The flags, judged BEFORE anything is prepared                                #
# --------------------------------------------------------------------------- #
def check_flags(args):
    """Everything about `--gpu-screen` that can be judged WITHOUT the systems,
    and the resolved docking parameters.

    F963: these three aborts used to live in `plan()`, which `batch` only
    calls once the WHOLE library has been prepared -- RESP, sqm and tleap
    included. A typo in `--gpu-batch-size` threw hours away before saying so.
    PROJECT §2: fail early and with instructions."""
    from . import dockengines, dockparams

    # the two numbers first: they need no toolchain, so a typo in them is
    # caught even on a machine that has no GPU binary to resolve
    batch_size(args)
    mem_limit(args)
    dp = dockparams.resolve(args)
    if not dockengines.engine(dp.engine).gpu:
        raise PreflightError(
            "--gpu-screen only applies to --dock-engine vina-gpu: the grouped "
            "invocation IS the `--ligand_directory` of the AutoDock-Vina-GPU "
            "2.1 binary.\n"
            "  With vina-cpu every ligand already runs in-process through the "
            "python API: there is no process to amortise.")
    return dp


def batch_size(args) -> int:
    """Ligands per invocation: `--gpu-batch-size`, or the default."""
    size = int(getattr(args, "gpu_batch_size", 0) or 0)
    if size < 0:
        raise PreflightError("--gpu-batch-size cannot be negative "
                             "(0 = the default).")
    return size or BATCH_SIZE_DEFAULT


def mem_limit(args) -> tuple:
    """(budget in MiB, was it given on the console?).

    Without `--gpu-mem-limit` the budget is what the kernel says is available,
    which is None where there is no /proc."""
    raw = getattr(args, "gpu_mem_limit", None)
    explicit = bool(raw)
    if explicit and int(raw) < 1:
        raise PreflightError("--gpu-mem-limit has to be >= 1 (MiB).")
    return (int(raw) if explicit else host_available_mib()), explicit


#: version of the identity payload. It is bumped whenever what makes a result
#: a DIFFERENT result changes, so that the index of an older run is simply not
#: recognised instead of being read with today's meaning.
#: 2 (F966): the compiled kernels joined the host binary.
KEY_VERSION = 2


def batch_key(receptor, center, box, dp, binary) -> str:
    """Identity of the ENGINE and the QUESTION of a batched docking: what
    both sides (the screening and the `dock` stage) can recompute on their
    own.

    It is what `dockengines.dock_one_gpu` recomputes to decide whether the
    file it found is the answer to the question it is being asked. Nothing is
    trusted to the file name. The other two halves of the identity cannot be
    recomputed from here and travel in the index entry: WHICH ligand the pose
    belongs to (`ligand_md5`) and WHO shared the invocation with it
    (`batch_digest`); `lookup` checks both."""
    payload = {
        "receptor": md5_or_none(receptor),
        "center": [float(c) for c in center],
        "box": [float(b) for b in box],
        # `seed` and `runs` are left out on purpose: the seed travels in the
        # index entry (one per pose file) and `runs` is how MANY independent
        # runs the stage asked for, which changes nothing in the search of one
        # ligand. Everything else (thread, search_depth, poses, energy_range,
        # spacing, min_rmsd, scoring function...) DOES change the result and
        # is in here.
        "params": {k: v for k, v in dp.as_dict().items()
                   if k not in ("seed", "runs")},
        "binary": md5_or_none(binary),
        # F966: the host binary only drives; what computes is the precompiled
        # OpenCL kernels next to it, and `make source` can rebuild them for
        # another architecture without the binary changing a byte.
        "kernels": kernel_md5s(binary),
        "engine": "vina-gpu",
        "mode": "ligand_directory",
        "version": KEY_VERSION,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def kernel_md5s(binary) -> dict:
    """md5 of the compiled OpenCL kernels that sit next to the binary.

    None for a kernel that is not there: `gpu_kernel_dir` is the one that
    refuses to run without them, this only describes what was used."""
    from . import dockengines

    if not binary:
        return {}
    d = Path(binary).resolve().parent
    return {k: md5_or_none(d / k) for k in dockengines.GPU_KERNELS}


def composition_digest(ligands: dict) -> str:
    """Identity of the COMPOSITION of a batch: which molecules went into the
    same invocation.

    F929 declares that the ligands of one invocation share the random stream,
    so this is part of the identity of every pose the invocation produced. It
    is computed over the manifest sorted by staged name: the ORDER the binary
    reads the directory in is not ours to impose (see the module docstring),
    so the digest answers 'were these the same molecules?' and nothing more."""
    payload = [[name, (ligands.get(name) or {}).get("md5")]
               for name in sorted(ligands)]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def md5_or_none(path) -> str | None:
    from . import dockengines

    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return dockengines.file_md5(p)


# --------------------------------------------------------------------------- #
# The index each system gets, and the lookup `dock_one_gpu` does               #
# --------------------------------------------------------------------------- #
def write_index(work: Path, entries: dict) -> None:
    """Merge `entries` into <work>/dock_gpu_batch.json (one entry per pose
    file). Merged and not overwritten: the runs of a `--dock-runs 3` screening
    arrive one seed at a time and the first ones must not be erased."""
    path = Path(work) / INDEX_NAME
    data = {"entries": {}}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            LOG.warning("screen: %s was unreadable and is rewritten.", path)
            data = {"entries": {}}
    data.setdefault("entries", {}).update(entries)
    data["note"] = (
        "F928: these pose files were produced by a GROUPED invocation of "
        "AutoDock-Vina-GPU 2.1 (--ligand_directory), not by one process per "
        "ligand. F929: inside one invocation the random stream is shared "
        "between the ligands, so the manifest of the batch is part of the "
        "identity of the result.")
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def lookup(out_pdbqt, seed: int, key: str, ligand) -> dict | None:
    """The index entry that answers EXACTLY this question, or None.

    Everything has to match, and `ligand` is not optional:

    * the file is there and not empty;
    * the seed is the one being asked for;
    * the key (receptor, centre, box, parameters, binary, kernels) is the one
      this run would produce;
    * **the pose belongs to THIS molecule** (F960): `ligand_md5` against the
      md5 of the `lig.pdbqt` the stage is docking now. Without this check a
      ligand re-prepared from another SMILES, at another pH, with another
      protonation or another tautomer got the poses of the OLD molecule back,
      with no invocation of the binary and with `batched: true` in the record;
    * **the batch it came out of is still the one it says** (F929/F960): the
      manifest is re-read from disk and its composition digest has to be the
      one written in the entry, and the slot this ligand was staged as has to
      still hold this very ligand.

    Anything else and the batch is ignored and the binary is invoked as usual:
    a stale file never passes for a result (the same gotcha as
    parmed/ante-MMPBSA)."""
    out_pdbqt = Path(out_pdbqt)
    path = out_pdbqt.parent / INDEX_NAME
    if not path.exists() or not out_pdbqt.is_file() \
            or out_pdbqt.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    entry = (data.get("entries") or {}).get(out_pdbqt.name)
    if not entry:
        return None
    if int(entry.get("seed", -1)) != int(seed) or entry.get("key") != key:
        return None
    if not entry.get("ligand_md5") \
            or entry["ligand_md5"] != md5_or_none(ligand):
        return None
    return entry if _composition_still_holds(entry) else None


def _composition_still_holds(entry: dict) -> bool:
    """Is the batch this entry names still the batch that produced it?

    It is not a checksum for its own sake: F929 says the composition is part
    of the identity of the result, so a result whose composition cannot be
    read back, or is not the one recorded, is a result that cannot be
    attributed."""
    try:
        man = json.loads(
            Path(entry.get("manifest", "")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    ligands = man.get("ligands") or {}
    if composition_digest(ligands) != entry.get("batch_digest"):
        return False
    slot = (ligands.get(entry.get("staged_as", "")) or {}).get("md5")
    return bool(slot) and slot == entry.get("ligand_md5")


# --------------------------------------------------------------------------- #
# Building the plan out of the prepared systems                                #
# --------------------------------------------------------------------------- #
def plan(systems, args) -> Plan:
    """Check that these systems really are ONE screening, and say what is
    going to be run.

    A grouped invocation gives the binary one receptor, one centre and one box
    for every ligand of the batch. If the systems do not agree on those three
    things, grouping them would silently dock some of them in somebody else's
    box: it aborts instead, naming the one that disagrees.

    A ligand that CANNOT go into a grouped invocation (over the hard limits of
    the compiled kernel, F931; a ring the engine cannot read, F233; or one
    that does not fit the shared box, F9) is left out of the plan and named,
    not thrown at the batch and not turned into an abort of the whole campaign
    (F962/F967)."""
    from . import dockengines, dockparams, s05_dock
    from .paths import Paths

    if not systems:
        raise PreflightError("[screen] there is no prepared system to dock.")
    dp = check_flags(args)
    seeds = dockparams.run_seeds(dp)
    box_cli = s05_dock._parse_box(getattr(args, "box", None))

    jobs = []
    skipped: list = []
    center = box = receptor = None
    ref_name = ""
    for name, work in systems:
        p = Paths(Path(work))
        for needed, what in ((p.receptor_pdbqt, "receptor.pdbqt"),
                             (p.lig_pdbqt, "lig.pdbqt"),
                             (p.center_json, "center.json")):
            if not needed.is_file():
                raise PreflightError(
                    f"[screen] '{name}' has no {what}: the grouped docking "
                    f"runs once every system is prepared up to '{PREP_LAST}'.")
        cands = s05_dock._candidates(
            json.loads(p.center_json.read_text(encoding="utf-8")))
        if len(cands) > 1:
            raise PreflightError(
                f"[screen] '{name}' has {len(cands)} candidate boxes "
                "(--pockets > 1) and a grouped invocation takes ONE box for "
                "the whole batch.\n"
                "  Options: --pockets 1, or drop --gpu-screen (one process "
                "per ligand, which docks in every cavity and compares them).")
        cand = cands[0]
        this_center = [float(c) for c in cand["center"]]
        this_box = [float(b) for b in (box_cli or cand.get("box")
                                       or s05_dock._default_box(p.lig_pdbqt,
                                                                1))]
        # F962/F967: the whole library is judged HERE, before one invocation
        # and before the campaign has anything to lose. PreflightError is not
        # a StageError, so raising it from inside the staging loop (where this
        # used to happen) was not caught by anything -- not even by
        # --continue-on-error, which is what the MANUAL's own example uses.
        try:
            dockengines.check_gpu_ligand(p.lig_pdbqt)       # F233 + F931
            s05_dock._check_ligand_fits(p.lig_pdbqt, this_box, 1)   # F9
        except PreflightError as e:
            skipped.append((name, str(e).splitlines()[0]))
            continue
        if center is None:
            center, box, receptor, ref_name = (this_center, this_box,
                                               p.receptor_pdbqt, name)
        else:
            _same_or_abort("centre", ref_name, center, name, this_center)
            _same_or_abort("box", ref_name, box, name, this_box)
            if md5_or_none(p.receptor_pdbqt) != md5_or_none(receptor):
                raise PreflightError(
                    f"[screen] the receptor of '{name}' is not the one of "
                    f"'{ref_name}' (different md5), and a grouped invocation "
                    "gives the binary a SINGLE --receptor.\n"
                    "  Options: screen each receptor on its own, or drop "
                    "--gpu-screen.")
        rank = int(cand.get("rank", 1))
        outs = {sd: (p.dock_out if dp.runs == 1 else p.dock_out_run(rank, i))
                for i, sd in enumerate(seeds, 1)}
        jobs.append(Job(name=name, work=Path(work), ligand=p.lig_pdbqt,
                        outputs=outs))

    if skipped:
        LOG.warning(
            "screen: %d of %d ligand(s) cannot go into a grouped invocation "
            "and are left OUT of it (F962):\n%s\n  They are NOT dropped in "
            "silence: the 'dock' stage runs each of them on its own and fails "
            "there with the real reason (with --continue-on-error the rest of "
            "the campaign goes on).",
            len(skipped), len(systems),
            "\n".join(f"    {n}: {why}" for n, why in skipped))
    if not jobs:
        raise PreflightError(
            "[screen] not one ligand of the library can be docked in a "
            "grouped invocation:\n"
            + "\n".join(f"    {n}: {why}" for n, why in skipped)
            + "\n  Options: --dock-engine vina-cpu (no such limits), or drop "
              "--gpu-screen and dock them one at a time.")

    dockengines.check_gpu_params(dp, box, dp.gpu_box_limit)
    limit, explicit = mem_limit(args)
    return Plan(jobs=jobs, receptor=receptor, center=center, box=box,
                seeds=seeds, dp=dp, root=_root_of(args),
                batch_size=batch_size(args), mem_limit_mib=limit,
                mem_limit_explicit=explicit, skipped=skipped)


def _root_of(args) -> Path:
    """Where the batch directories go: the folder of the `batch` itself.

    F965: this used to be `Path(args.output)` and `-o` defaults to None, so
    `batch --gpu-screen` without `-o` died with a bare `TypeError`. There is
    ONE place that knows what `batch` does without `-o`, and it is `batch`."""
    from .batch import base_dir

    return base_dir(args)


def _same_or_abort(what: str, ref_name: str, ref, name: str, value) -> None:
    if any(abs(a - b) > 1e-6 for a, b in zip(ref, value)):
        raise PreflightError(
            f"[screen] the docking {what} of '{name}' is {value} and that of "
            f"'{ref_name}' is {ref}: a grouped invocation docks every ligand "
            f"of the batch in the SAME {what}.\n"
            "  The usual cause is that the box is derived from the size of "
            "each ligand: fix it for everybody with --box X,Y,Z.\n"
            "  The other option is to drop --gpu-screen (one process per "
            "ligand).")


# --------------------------------------------------------------------------- #
# Running it                                                                   #
# --------------------------------------------------------------------------- #
def run(pl: Plan) -> dict:
    """Dock every ligand of the plan, with one invocation per (seed, batch).

    Returns a report: how many (ligand, run) pairs got poses and which ones
    did not. A ligand the binary skipped is NOT lost in silence: it gets no
    index entry, so the `dock` stage invokes the binary for it on its own and
    fails with the real reason if the ligand is the problem."""
    key = batch_key(pl.receptor, pl.center, pl.box, pl.dp, pl.dp.gpu_bin)
    want = len(pl.jobs) * len(pl.seeds)
    measurable = rss_probe(pl.root) is not None
    report = {"key": key, "batches": [], "missing": [], "ligands": len(pl.jobs),
              "invocations": 0, "batch_size_start": pl.batch_size,
              "mem_limit_mib": pl.mem_limit_mib, "rss_measurable": measurable,
              "skipped": list(pl.skipped)}
    LOG.info("screen: %d ligand(s) x %d run(s) with ONE invocation of "
             "AutoDock-Vina-GPU 2.1 per batch of %d (F928).",
             len(pl.jobs), len(pl.seeds), pl.batch_size)
    if not measurable:
        # F961: no number is better than a number that is somebody else's
        LOG.warning(
            "screen: the peak memory of each invocation CANNOT be measured on "
            "this machine (GNU %s is not there), so the batch is NOT adapted "
            "to what the binary really takes: --gpu-batch-size %d is used as "
            "given. Install GNU time, or put the ceiling on by hand with "
            "--gpu-batch-size (F961).",
            _gnu_time_name(), pl.batch_size)
    elif pl.mem_limit_mib:
        LOG.info("screen: host memory budget %d MiB (%s). The peak of each "
                 "invocation is measured with `%s -v`, which reports the "
                 "maximum resident size of THAT invocation and of nothing "
                 "else, and the batch is shrunk if it does not fit (F930).",
                 pl.mem_limit_mib,
                 "--gpu-mem-limit" if pl.mem_limit_explicit
                 else "MemAvailable of this machine", _gnu_time_name())
    else:
        LOG.warning(
            "screen: the available host memory could not be read "
            "(/proc/meminfo is not there), so the batch cannot be adapted to "
            "this machine: --gpu-batch-size %d is used as given. Put a "
            "ceiling on it with --gpu-mem-limit MiB (F930).", pl.batch_size)

    size = pl.batch_size
    for si, seed in enumerate(pl.seeds, 1):
        pending = list(pl.jobs)
        bi = 0
        while pending:
            group, pending = pending[:size], pending[size:]
            bi += 1
            bdir = pl.root / "screen" / f"seed{seed}" / f"batch{bi:04d}"
            got, peak = _one_invocation(pl, group, seed, bdir, key)
            report["invocations"] += 1
            missing = [j.name for j in group if j.name not in got]
            report["batches"].append(
                {"seed": seed, "run": si, "batch": bi, "ligands": len(group),
                 "ok": len(got), "missing": missing, "dir": str(bdir),
                 "peak_rss_mib": peak})
            report["missing"] += [{"seed": seed, "ligand": n} for n in missing]
            if missing:
                shown = ", ".join(missing[:10])
                LOG.warning(
                    "screen: batch %d (seed %d) left %d of %d ligand(s) "
                    "without poses: %s%s. They are NOT lost: the dock stage "
                    "runs the binary for each of them on its own and fails "
                    "with the real reason if the ligand is the problem "
                    "(F928).", bi, seed, len(missing), len(group), shown,
                    " ..." if len(missing) > 10 else "")
            size = _resize(size, len(group), peak, pl.mem_limit_mib)
    LOG.info("screen: %d invocation(s) of the binary instead of %d; %d of %d "
             "(ligand, run) pairs got poses.", report["invocations"], want,
             want - len(report["missing"]), want)
    return report


def _resize(size: int, n: int, peak, limit) -> int:
    """New batch size after measuring an invocation.

    The footprint per ligand is taken as peak/n, which OVER-attributes the
    fixed cost of the process (OpenCL context, grids, receptor) to each
    ligand. That is on purpose: it errs towards a smaller batch, which is the
    safe side. It never grows the batch above what was asked for."""
    if not peak or not limit or n < 1:
        return size
    per_ligand = max(1, peak // n)
    fits = max(1, limit // per_ligand)
    if fits >= size:
        return size
    LOG.warning(
        "screen: the last invocation peaked at %d MiB for %d ligand(s) "
        "(%d MiB each, MEASURED for that invocation alone) and the budget is "
        "%d MiB: the next batches "
        "go from %d to %d ligand(s) (F930).",
        peak, n, per_ligand, limit, size, fits)
    return fits


def _one_invocation(pl: Plan, group, seed: int, bdir: Path, key: str):
    """Stage the ligands, run the binary ONCE and hand the poses out.

    Returns (names that got poses, measured peak RSS in MiB)."""
    from . import dockengines

    in_dir, out_dir = bdir / "in", bdir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for i, job in enumerate(group, 1):
        # F233/F931 ran in `plan()`, over the WHOLE library and before a
        # single invocation: here there is nothing left to refuse (F962).
        staged = in_dir / STAGED_FMT.format(i)
        shutil.copyfile(job.ligand, staged)
        manifest[staged.name] = {"system": job.name,
                                 "ligand": str(job.ligand),
                                 "md5": md5_or_none(job.ligand)}
    digest = composition_digest(manifest)
    manifest_path = bdir / "manifest.json"
    manifest_path.write_text(json.dumps(
        {"seed": seed, "key": key, "batch_digest": digest,
         "order_note": (
             "F929: the order in which the binary reads this directory is "
             "the one std::experimental::filesystem::directory_iterator "
             "gives and molechestra does not impose it; the random stream is "
             "SHARED between the ligands of one invocation, so this list is "
             "part of the identity of the result."),
         "ligands": manifest}, indent=2), encoding="utf-8")

    kernel_dir = dockengines.gpu_kernel_dir(Path(pl.dp.gpu_bin))
    argv = gpu_batch_argv(Path(pl.dp.gpu_bin), kernel_dir, str(pl.receptor),
                          in_dir, out_dir, pl.center, pl.box, pl.dp, seed)
    # F961: the invocation reports ITS OWN peak, or there is no peak at all
    report = rss_probe(bdir)
    script = dockengines.gpu_script(argv, kernel_dir, rss_report=report)
    name = f"dock_gpu_batch_seed{seed}_{bdir.name}"
    try:
        dockengines.run_gpu_with_retry(
            script, name=name, work=bdir, seed=seed,
            wrote=lambda: any(out_dir.iterdir()))
    except StageError as e:
        LOG.error(
            "screen: the batch %s of %d ligand(s) failed: %s\n"
            "  Nothing of this batch is used. The script is in %s and the "
            "dock stage will try each of its ligands on its own.",
            bdir.name, len(group), str(e).splitlines()[0],
            bdir / "scripts" / f"{name}.sh")
        # the peak of an invocation that died says nothing about the one that
        # works: the next batch is not resized from it
        return set(), None
    peak = peak_rss_mib(report) if report is not None else None

    got = set()
    for i, job in enumerate(group, 1):
        stem = STAGED_FMT.format(i)[:-len(".pdbqt")]
        produced = out_dir / (stem + OUT_SUFFIX)
        if not produced.is_file() or produced.stat().st_size == 0:
            continue
        text = produced.read_text(encoding="utf-8", errors="replace")
        if not dockengines.parse_affinities(text):
            LOG.warning("screen: %s came back without a single 'REMARK VINA "
                        "RESULT' and is not used.", job.name)
            continue
        dest = job.outputs[seed]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(produced, dest)
        write_index(job.work, {dest.name: {
            "seed": int(seed), "key": key,
            # F960: WHICH molecule this pose belongs to. Without it a
            # re-prepared ligand (another SMILES, another pH, another
            # protonation, another tautomer) got the poses of the old one.
            "ligand_md5": manifest[STAGED_FMT.format(i)]["md5"],
            # F929/F960: and WHO shared the invocation with it, which is part
            # of the identity of the result
            "batch_digest": digest, "batch": str(bdir),
            "batch_size": len(group), "manifest": str(manifest_path),
            "script": str(bdir / "scripts" / f"{name}.sh"),
            "staged_as": STAGED_FMT.format(i)}})
        got.add(job.name)
    return got, peak


def gpu_batch_argv(binary: Path, kernel_dir: Path, receptor: str,
                   in_dir: Path, out_dir: Path, center, box, dp,
                   seed: int) -> list:
    """argv of ONE grouped invocation.

    Deliberately identical to `dockengines.gpu_argv` except that `--ligand`
    and `--out` are replaced by `--ligand_directory` and `--output_directory`
    (main.cpp refuses `--ligand` together with `--ligand_directory`): the
    sampling parameters of a batched run are the same ones of a single run, so
    a batched result is not another protocol.

    The two directories go WITHOUT a trailing separator on purpose: main.cpp
    builds the output path as `out_dir + <rest of the input path>`, and that
    `<rest>` starts with the separator only if `ligand_directory` was given
    without one."""
    from .dockengines import _num

    argv = [
        str(binary),
        "--receptor", str(receptor),
        "--ligand_directory", str(in_dir).rstrip("/\\"),
        "--output_directory", str(out_dir).rstrip("/\\"),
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
    ]
    if int(dp.gpu_search_depth) > 0:
        argv += ["--search_depth", str(int(dp.gpu_search_depth))]
    return argv
