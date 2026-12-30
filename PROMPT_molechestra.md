# Build `mdprep`: a generalisable CLI pipeline for preparation + MD (protein-cofactor-ligand)

> Molechestra was developed under the working name mdprep; this is the original specification the project
> started from, and it keeps the name in use at the time.

## Context and source of truth
In this project you are going to build a command-line tool in **Python** called `mdprep`.
The full specification is in the document **`Protocolo_pipeline_MD_generalizable.docx`** (include it in the
repository). That document is **ground truth**: all of its commands, parameters and numbers are real and were
verified in the project it came from (Saccharomyces IRED: yeast enzymes + NADPH + dihydro-beta-carboline iminium).
**Do not change the defaults or the decisions of the protocol** beyond what the spec itself marks as "expose as an option".

Start by READING the whole `.docx` before writing any code. A summary of what it defines:
- **Goal (§1):** given any protein + any cofactor + any ligand (SMILES), reproducibly produce solvated
  `prmtop`/`inpcrd` + MD inputs + a replica orchestrator.
- **Philosophy (§1, §12):** SIMPLE. A CLI that orchestrates external tools (gemmi, pdb2pqr, RDKit, AutoDock
  Vina, Meeko, OpenBabel, AmberTools) through `subprocess`, with Python logic only where it is needed (ligand
  embedding, Kabsch). One module per stage (`s01_separate.py` … `s11_mdinputs.py`), `cli.py`, `shell.py`. No GUI, no
  server, no database. The state between stages is files on disk.
- **11 stages = 11 subcommands + `all`** (§4, §5, §7): separate, protonate, ligprep, recprep, dock, param,
  placepose, assemble, tleap, validate, md-inputs, run. Respect the exact commands and gotchas of §5, §8, §9, §11.
- **Acceptance test (§13):** the software is correct if it reproduces the 4 systems (P53110, PRO3 dimer, LYS9,
  DFR1) within tolerance: number of atoms, expected DBC/NPH, charge 0, NaCl pairs, affinities ~±1-2 kcal/mol,
  salt concentration 149.9-151.6 mM. Implement it as an acceptance suite.

## Computing environment: ONE SINGLE conda env
Everything runs on WSL2/Ubuntu with Miniconda. Unlike §3 of the document (which describes 3 separate envs),
**this project uses ONE SINGLE conda environment** that holds the whole stack, and every binary is invoked
directly from that active env (no cross `conda run -n <other>`):
- The env (suggested name: `mdprep`) brings together the "docking" stack (RDKit, AutoDock Vina, Meeko, pdb2pqr/PROPKA,
  OpenBabel, gemmi, NumPy) **plus** AmberTools 26 (`ambertools-dac=26` from the **dacase** channel). The spec already states
  that both usually coexist; if the conda solver gets stuck, use `mamba` and combine channels
  (`-c conda-forge -c bioconda -c dacase`).
- **AmberTools gotcha:** after activating the env you have to `source $CONDA_PREFIX/amber.sh` to set `AMBERHOME` before
  calling tleap/antechamber/parmchk2/parmed/cpptraj. The `run()` of `shell.py` must guarantee that `source`
  (or export `AMBERHOME`) for the stages that use AmberTools.
- The preflight checks that the CLI runs inside the right env (or that the binaries are on the PATH) and that
  `AMBERHOME` was set; if not, it aborts with instructions to create/activate the env.
- `pmemd.cuda` is NOT in free AmberTools -> allow `--engine sander` for testing; GPU production runs on
  the licensed machine. Respect the PowerShell->WSL gotcha (commands into a `.sh` file, never complex inline).

## ADDED requirements (on top of everything in the document)
These five points are my explicit request and have to be solved properly, without breaking anything in the spec:

### 1. Robust error handling
- **Preflight** at the start of every subcommand (and of `all`): check that the conda env is active, that the
  needed binaries exist and that the input files of that stage are there; if something is missing, abort with a clear
  message (what is missing and how to install/generate it) **before** touching anything.
- Every `subprocess` is checked: if the exit code is not 0, capture and show the `stderr`, state the stage and the
  exact command that failed, and exit with a **non-zero exit code**. No silent failures.
- Typed exceptions of our own (e.g. `PreflightError`, `StageError`, `ValidationError`) with actionable messages.
- In `all` (and in ranges, see point 3): **stop at the first failure**, saying at which stage it stopped and how
  to resume from there.
- Consistency checks as hard errors: formal charge of the SMILES == `-nc` of antechamber; NATOM of the
  prmtop == NATOM of the inpcrd; net charge 0; and so on (§10).

### 2. Log generation
- Use the `logging` module. For each run, a log file in the work directory
  (e.g. `work/logs/mdprep_<subcommand>_<YYYYmmdd-HHMMSS>.log`), in addition to the console output.
- Record: the **exact external command** that was run, its stdout/stderr, and the **decisions of the pipeline**:
  state reassignments of His/Asp/Glu/Lys/Cys and the disulfides that were detected (§2 stage 2), the pose that was chosen with its
  affinity and productive distance (§7), the number of waters counted and the `N` of NaCl pairs (§9), tleap warnings (§10),
  control distances of the placed pose. Levels INFO/DEBUG/WARNING/ERROR; flags `--verbose`/`--quiet`.
- The log has to be enough to audit and reproduce a run without running it again.

### 3. Starting from more than one point (resumable / partial inputs)
- The subcommands are already independent (each one reads the outputs of the previous one from disk). On top of that:
  - `all --from <stage> --to <stage>`: run only a **range** of stages.
  - `--skip-existing` (skip stages whose outputs already exist and are valid) and `--force` (recompute).
  - A JSON **state manifest** in the work dir (`state.json`) recording which stages were completed and with
    which inputs/hashes, so a run can be resumed safely.
- **Key case:** if the user **already has `prmtop`/`inpcrd`** (or only the complex, or only the pose), they must be able
  to enter straight at the matching stage. In particular `md-inputs` + `run` must work with only
  `prmtop`/`inpcrd` present, without re-preparing anything upstream. Document the minimum preconditions of each
  entry point.

### 4. Docking box centred on the ligand OR on the cofactor
- Expose `--center-on {cofactor,ligand,xyz}`:
  - `cofactor` (**default**, the current behaviour of the spec): centre = `--center-atom` of the cofactor (default
    `C4N` of NADPH).
  - `ligand`: centre = centroid (or chosen atom) of an earlier ligand position (co-crystallised ligand
    or reference pose present in the structure). If `ligand` is requested but there is no ligand position
    available, a clear error explaining the precondition.
  - `xyz`: explicit `--center-xyz X,Y,Z`.
- Keep `--box` (default 20,20,20 Å), `--center-atom`, exhaustiveness 32, 20 poses, seed 42 (§5 stage 5).

### 5. Live output on screen (foreground)
- The `run()` helper of `shell.py` must **stream line by line** the stdout/stderr of each subprocess
  to the console **at the same time** as it writes it to the log (a "tee" effect) - do NOT capture everything and dump it at the end.
- That way, if the command runs in the foreground (without `&`), the user sees the progress in real time (docking, tleap,
  MD can all be long). It may detect a tty for formatting, but the streaming must always happen in the foreground.
- Long stages should print readable progress (current stage, step, counters).

## Deliverables
1. The `mdprep/` package with the structure of §12 and all the subcommands.
2. An `environment.yml` file that creates the **single** conda env with the whole stack (docking + `ambertools-dac=26`).
3. `templates/` with the 6 `.in` files (mini1/2/3, heat, eq, md) and the orchestrator, parameterisable (§9).
4. `cofactors/` with `nadph.prep`, `nadph.frcmod` and the `nadph.map` map of §8.3 as an example.
5. A README with installation (create/activate the env, `source amber.sh`), how to run each subcommand, how to
   resume/enter at an intermediate point, and how to choose the centre of the box.
6. An acceptance suite that reproduces the numbers of §13.

Priority: **fidelity to the protocol** (the numbers/decisions already validated) + **simplicity**. Do not introduce
heavy frameworks. The 5 added requirements are integrated into `shell.py`/`cli.py` and into each stage module, without
altering the scientific defaults.
