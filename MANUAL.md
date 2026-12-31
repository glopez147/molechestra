# User manual — molechestra

**Version 0.1.0** · Preparation and molecular dynamics of protein–cofactor–ligand complexes

---

## Contents

1. [What molechestra does](#1-what-molechestra-does)
2. [Installation](#2-installation)
3. [Getting started: a complete case](#3-getting-started-a-complete-case)
4. [Concepts you need to be clear about](#4-concepts-you-need-to-be-clear-about)
5. [The eleven stages](#5-the-eleven-stages)
6. [Workflows](#6-workflows)
7. [Running the dynamics](#7-running-the-dynamics)
8. [Analysing the dynamics](#8-analysing-the-dynamics)
9. [The library: not repeating work](#9-the-library-not-repeating-work)
10. [Option reference](#10-option-reference)
11. [When something goes wrong](#11-when-something-goes-wrong)
12. [Files it produces](#12-files-it-produces)

---

## 1. What molechestra does

`molechestra` takes a **crystallographic structure** (PDB or mmCIF) and the **SMILES
of a substrate**, and produces a system ready for molecular dynamics in Amber:
topology, solvated coordinates and the MD input files. Then, optionally, it runs
the dynamics.

Under the hood it orchestrates standard tools — gemmi, pdb2pqr, RDKit, AutoDock
Vina, Meeko, Open Babel, fpocket and AmberTools — in eleven chained stages. Each
stage is a subcommand that can be run, reviewed and repeated separately.

**The non-trivial things it solves:**

- It deduces the cofactor's chemistry from the mmCIF's own dictionary, instead
  of guessing it from the geometry (which is where programs get it wrong).
- Among the docking poses it picks the one with a catalytically productive
  geometry, not merely the best affinity.
- It computes the ligand and cofactor charges at the same level the protein
  force field was built with (RESP HF/6-31G(d), §7.4.2).
- It stores everything expensive that it computes — geometries and parameters —
  and reuses it.
- It warns, instead of carrying on silently, when the structure has problems
  that would ruin the simulation.

**What it does not do:** it does not parameterise hemes other than heme b and
heme c (heme a, o, siroheme) on its own: those come in with your own parameters
or through `molechestra mcpb` (§7.3). Heme c goes only through MCPB.py + Psi4. Structural ions, sites with packages taken from outside
(Fe4S4, ZAFF Zn, P450 heme from the MCPB.py tutorial), Fe2S2 and Fe3S4 with parameters derived by molechestra
(`--fes-state`), heme b with any other
axial ligand, and monoatomic metals via MCPB.py are covered. And it does not
interpret the results for you.

---

## 2. Installation

A single command on a clean machine:

```bash
molechestra install
```

It creates the conda environment `molechestra` with everything that installs without
registration, and a second environment, `molechestra-qm`, with **Psi4** (free), which
computes the RESP charges (§7.4.2; `--no-qm` to skip creating it). It then
**prints on screen** what has to be downloaded by hand, from where and where to
put it: licensed Amber (if you want `pmemd.cuda` for GPU).

To see what is there and what is missing at any time:

```bash
molechestra doctor
```

After activating the environment you have to load Amber:

```bash
conda activate molechestra
source $CONDA_PREFIX/amber.sh        # or the amber.sh of your licensed Amber
```

> **Note:** `pmemd.cuda` does not come with free AmberTools. To test without a
> GPU use `--engine sander`, which is included (it is much slower: it is good
> for validating that the system runs, not for production).

---

## 3. Getting started: a complete case

An imine reductase with NADPH and a substrate, from the structure to the MD:

```bash
molechestra all \
  --structure 5G6R.cif \
  --smiles "C1=[NH+]CCc2c1[nH]c1ccccc21" \
  --cofactor-resname NDP \
  --cof-reactive C4N --center-atom C4N \
  --lig-reactive C1 \
  -o systems/my_system --system-name MYSYS
```

That leaves in `systems/my_system/` the topology (`MYSYS.prmtop`), the
coordinates (`MYSYS.inpcrd`), the Amber input files (minimisation, heating,
equilibration and production) and the replica orchestrator. To run the dynamics:

```bash
molechestra run -o systems/my_system --systems systems/my_system --engine pmemd.cuda
```

If something fails, the program says at which stage and how to resume without
redoing what came before.

### Without writing flags: `molechestra gui`

For those who would rather not assemble the command by hand there is a very
basic window. It is **a separate option**: the command line keeps working
exactly as before.

```bash
molechestra gui            # opens with 'all'
molechestra gui batch      # or with whichever subcommand you want
```

- The subcommand is chosen at the top. The sections are on the left: first
  **Essentials** (structure, SMILES, output, cofactor, stage range), then the
  subcommand's own sections and then one per option group of the common ones.
  `analyze`, which has more than seventy options of its own, comes in six:
  *analyses and output*, *trajectory: frames, water and imaging*, *atoms
  measured, fit and references*, *site, reaction and native contacts*,
  *clustering of binding modes* and *PCA and MM/GBSA* — the same groups
  `molechestra analyze --help` prints. The program's options appear, each with
  its help text beside it. Deprecated ones (which the CLI accepts for
  compatibility) and repeated shortcuts (`--gaff`, which is `--ff-ligand
  gaff`) are not shown.
- The fields come with **the program's defaults** already filled in and can be
  changed. When the help text describes the default instead of giving a value
  ("all of them", "the pipeline's"), the field is left empty: empty means the
  default.
- **Options with fixed values are chosen from a list** and cannot be typed by
  hand: water model, salt ions, reaction, thermostat, and so on. Some have a
  list of **suggestions that can be edited**, because they also accept another
  value: `--engine` (any binary), `--charge` (`auto` or an integer),
  `--protein-ff`, `--ntwprt`. Files and folders are chosen with the `...`
  button.
- **Options that do not apply are greyed out**, with the reason in front of
  their help text, and they do not enter the command. For example: with
  `--no-cofactor`, all the cofactor ones (and `--cof-reactive`,
  `--lig-reactive`, `--center-atom`); `--center-residues` without
  `--center-on residues`; the fpocket ones if the box does not go into a
  pocket; `--gamma-ln` without a Langevin thermostat; the RESP ones with
  `--am1bcc`; the salt ions with `--salt-mM 0`; the MCPB, GaMD and SLURM ones
  without their main option.
- **In `analyze`, an option is greyed out when its analysis is not going to
  run.** With `--analyses rmsd` the twenty-odd clustering ones go grey, and so
  do `--rmsf-mask`, `--pca-modes` and the MM/GBSA ones; `--igb` and the rest of
  MM/GBSA are grey with the default `--analyses all`, because MM/GBSA is
  outside `all` and has to be asked for by name. Within the clustering, each
  algorithm shows **its own** parameters: `--cluster-linkage` only with
  `hieragglo`, `--cluster-minpoints`/`--cluster-kdist` only with `dbscan`, and
  so on — the window reads the same table `analyze` validates against, so the
  two cannot disagree. Of the grouped GPU screening, `--gpu-screen` is offered
  only with `--dock-engine vina-gpu` and not with
  `--proteins-file`/`--proteins-dir` (every protein is a different receptor),
  and `--gpu-batch-size`/`--gpu-mem-limit` only in `batch` and with
  `--gpu-screen` on, which is the only place that reads them.
- **Defaults that depend on another option are recalculated on their own** as
  long as you do not touch them: changing `--replicas` makes `--seeds` show one
  seed per replica; with `--hmr`, `--dt` becomes 0.004; with `--no-cofactor`,
  the box goes to fpocket and the pose is chosen by affinity; with
  `--dock-preset`, you see that preset's exhaustiveness, poses and runs; in
  `batch`, the output is `systems`. Since those are the values the program
  would use anyway, they do not enter the command.
- **Several SMILES (screening):** next to `--smiles` there is a **several
  (.smi)...** button: you choose the file (one SMILES per line, with an optional
  name) and the window switches to the `batch` subcommand keeping whatever you
  had already changed.
- What you changed is shown **in blue**, and a counter at the bottom says how
  many options will enter. A value that makes no sense (3.5 replicas, say) or a
  self-contradictory combination (`--verbose` with `--quiet`, `--from` after
  `--to`, `--center-on xyz` without `--center-xyz`, a mandatory option left
  empty) is marked in red and blocks the run. The **search option** box filters
  by name or by help text.
- **An abort you would only have seen hours later is shown now.** The window
  does not re-check anything on its own: it hands what the fields have to the
  program's own validators (the clustering, the solvent, the imaging and the
  atom selections of `analyze`, and the flag check of `--gpu-screen`) and shows
  the message they would print. So `--cluster-algorithm dbscan` without
  `--cluster-minpoints`, `--keep-water` together with `--analyses mmgbsa`, a
  mask with a blank in it or `--gpu-batch-size -5` block **Run** before the
  preparation of a library costs an hour of sqm.
- At the bottom you see, live, **the command that will be run**. Only what you
  changed goes in: whatever you leave alone keeps the default, exactly as if you
  had written the command without that option.
- **Run** closes the window, prints the command in the terminal (so you can copy
  or repeat it) and executes it right there, exactly as if you had typed it:
  same output, same logs, same `state.json`. **Cancel** runs nothing and leaves
  the assembled command printed.

It is for Linux with a desktop. You have to open it from a desktop terminal, or
over ssh with `ssh -X`. Without a display it warns and exits. It uses tkinter,
which already ships with the conda environment's Python.

---

## 4. Concepts you need to be clear about

These are the points that most often cause a badly prepared system, or a result
that does not support what you wanted to show.

### 4.1 The SMILES has to be the reactive species

The ligand **always** comes in through `--smiles`, never derived from a PDB. And
the SMILES has to describe the molecule as it reacts, with its protonation and
its formal charge. If the substrate reacts as an iminium, it is written as an
iminium (`[NH+]`), not as the neutral amine.

Why it matters: the SMILES formal charge is what gets passed to `antechamber`,
and it determines the partial charges of the whole ligand. On top of that,
deriving the ligand from a geometry-only PDB leads RDKit or Open Babel to
perceive the protonation state wrongly, silently.

### 4.2 The reactive atoms

What defines whether a pose is "productive" is the reaction geometry. There are
two ways to give it: **say what the reaction is** (recommended) or give the
atoms one by one.

#### Saying what the reaction is: `--reaction`

```bash
molechestra all --structure 5G6R.cif --cofactor-resname NDP   --smiles "C1=[NH+]CCc2c1[nH]c1ccccc21"   --reaction imine-reduction -o systems/5G6R
```

From that, the following follow automatically:

- the **cofactor's reactive atom**, according to which species it is (C4N in
  NADPH, N5 in a flavin);
- **the atom that centres the docking box**, which is the same one. (Even
  without `--reaction`, if you do not pass `--center-atom` and the cofactor has
  no C4N, the box is centred on the reactive atom of its species — N5, the FE of
  a heme — or, if molechestra does not know it, on the cofactor's centroid, and it
  says so);
- the **ligand atom**, identified by a SMARTS pattern (in an imine reduction,
  the carbon of the `C=N⁺`). **You do not need to know what it will be called**,
  which is the underlying problem: the names are invented by `ligprep`, that is,
  afterwards;
- the **catalytic residue**, when the reaction uses one (the Tyr of a KRED, the
  Ser of a lipase);
- the **NAC criterion** (distance and angle range) with its citation, which
  `analyze` later applies on its own and `methods` writes down.

The complete catalogue, with the thresholds and the reference for each
criterion:

```bash
molechestra params --reactions
```

| `--reaction` | Chemistry | Enzymes |
|---|---|---|
| `imine-reduction` | hydride C4N → iminium C | IRED, RedAm |
| `ketoreduction` | hydride C4N → carbonyl C, plus a proton from the Tyr | KRED, ADH, SDR |
| `ene-reduction` | hydride N5 → Cβ, plus a proton from the Tyr | ERED, Old Yellow Enzyme |
| `amine-oxidation-flavin` | amine Cα–H → N5 | MAO-N, DAAO |
| `transamination` | amine → C4' of the PLP | amine transaminases |
| `ser-hydrolase` | Ser OG → carbonyl C | lipases, esterases |
| `cys-nucleophile` | Cys SG → electrophilic C | nitrilases, Cys proteases |
| `amine-oxidation-tpq` | amine → C5 of the TPQ | copper amine oxidases |
| `ammonia-lyase-mio` | amine → MIO methylidene | PAL, TAL, HAL |
| `hydrolase-kcx` | Lys carbamate → Ser | class D β-lactamases |
| `nitrile-hydratase` | Cys-SOH → nitrile C | NHase |

**Anything you pass by hand wins.** If you pass `--cof-reactive` on top of
`--reaction`, yours rules.

#### Two things molechestra does NOT decide on its own

1. **If the SMARTS pattern matches more than one atom, it aborts.** The 3ZDN
   substrate has two carbons bound to nitrogen and only one of them is the
   reactive one, so you have to choose:

   ```
   [reaction] the group '[CX4;H1,H2][NX3,NX4+]' appears 2 times in the ligand
   (atoms C8, C11): molechestra will not choose for you.
     Pass the atom with --lig-reactive INDEX (RDKit index, in SMILES order).
   ```

   Keeping "the closest one" would bias pose selection towards the answer you
   want to see.

2. **If there are several candidate catalytic residues near the site, same
   thing.** You choose with `--catalytic-residue TYR=A:152`. When there is only
   one it takes it, but it says so with a warning so that you can check.

It also aborts if the **redox state** does not add up: asking for
`imine-reduction` with `NAP` (which is NADP⁺, the oxidised form) makes no sense,
and the message explains why.

#### Giving the atoms by hand

This still works exactly as it always did, and it is what you have to use if
your chemistry is not in the catalogue:

- `--cof-reactive` — the cofactor atom. `C4N` by default (NADPH's). **For a
  flavoenzyme it is `N5`.**
- `--lig-reactive` — the ligand atom.

With those two, the default criterion (`--select-by distance`) picks the pose
that leaves them closest. Without them, or with `--select-by affinity`, the pose
with the best Vina affinity is chosen, which is not the same thing.

`--lig-reactive` accepts an atom name (`C7`) or an index. **The names are
generated by molechestra** by walking the atoms in SMILES order: `N1`, `C1`, `C2`…
To find out which is which, run `molechestra ligprep --smiles "..." -o /tmp/x` and
look at `/tmp/x/lig_ref.pdb`.

> **A side effect worth having:** when the reaction uses a catalytic residue
> instead of a cofactor (lipases, nitrilases), `--select-by distance` **also
> works on cofactor-free enzymes**, instead of having to trust the Vina score,
> which does not distinguish the productive binding mode.

### 4.3 The cofactor charge comes from the mmCIF

A crystallographic cofactor arrives without hydrogens and without bond orders.
Instead of guessing them from the geometry, molechestra reads the `_chem_comp_bond`
block that the RCSB mmCIF carries, and from there deduces protonation and formal
charge at physiological pH.

This happens on its own and usually gets it right (NADPH → −4, oxidised FAD →
−2). If you need to force it: `--cofactor-charge N`.

> **That is why it is better to download the `.cif` from RCSB and not a `.pdb`**:
> the PDB does not carry the chemical dictionary, and without it perception goes
> back to being geometry-based.

### 4.4 Which part of the structure to simulate

An asymmetric unit usually carries several copies of the protein. Simulating all
of them multiplies the cost without adding anything, unless the active site is
at an interface. You choose with `--chains`:

```bash
--chains A          # chain A only
--chains A,B        # the dimer
```

The cofactor is filtered by the same criterion (a cofactor without its protein
is left floating in water). If the cofactor has a different chain identifier,
pass it with `--cofactor-chains`. Monoatomic metal ions of the discarded chains
also leave with their protein (unless they touch the one that stays, within
3.5 Å: an interface ion), whatever metal model is in use; `separate` records
this in the log. A cluster or prosthetic group from another chain (SF4, HEM…)
does not: it still stops the run.

To decide: look at whether the residues around the active site come from one
chain or several. In an imine reductase the site is at the dimer interface and
you need both; in a monoamine oxidase it is inside a monomer and one is enough.

### 4.5 Docking is not deterministic, and that is why it is repeated

Vina is a stochastic algorithm: two runs with different seeds can give different
poses. **A single run says nothing about whether the search converged**, and
that pose is the one that then goes into 50 ns of dynamics.

That is why molechestra's default (`--dock-preset publication`) does **three
independent runs** with different seeds and **measures whether they agree**:

- if the best poses of the three fall within **2.0 Å** of each other (the
  standard "correct pose" threshold in docking validation) and the score varies
  by no more than 0.5 kcal/mol → **converged**;
- if not → it warns, and you have to look at the poses by hand or raise the
  sampling (`--dock-preset exhaustive`) before spending GPU time.

The verdict is left in `dock_energies.json`, in the `convergence` field, next to
everything that has to be reported in methods (engine and version, box centre
and size, sampling settings, seeds).

#### The seed reproduces the run on YOUR machine, not on another one

With the same seed and the same inputs, molechestra gives the same pose **every time
on the same computer**. On **another computer, not necessarily**: this was
measured (2026-11-21) with the same Vina 1.2.7 package — the `.so` with the same
md5 —, the same `receptor.pdbqt`, the same `lig.pdbqt` and seed 42, on two
machines (Ryzen 9 / glibc 2.39 and Ryzen 7 / glibc 2.35): the **best** pose
agreed, but the rest of the list did not, and with it changed the pose that
`--select-by distance` picks and even how many waters go into the box. The
thread count has no influence (`cpu=0/8/16/24` give the same) and scoring a
fixed conformation gives identical values on both: the difference shows up in
the Monte Carlo search.

What to do about it:

- **Do not compare poses across machines** expecting them to agree. If you need
  them to agree, carry the `dock_out.pdbqt` with you and continue with
  `--from placepose --use-pose N`.
- In methods, the correct sentence is "seed 42, reproducible on the same
  machine". That is what `molechestra methods` writes.
- The machine is recorded in the bundle (`entorno.json`: platform, processor and
  libc version), which is what lets you explain afterwards why two "identical"
  runs did not give the same result.

**The presets:**

| Preset | exh. | poses | runs | What for |
|--------|------|-------|------|----------|
| `screen` | 8 | 9 | 1 | Screening many ligands (these are Vina's own defaults) |
| `publication` | 32 | 20 | 3 | **Default.** A complex that is going into dynamics |
| `exhaustive` | 64 | 30 | 5 | Flexible ligands, or when `publication` does not converge |
| `legacy` | 32 | 20 | 1 | Reproducing systems prepared before the presets existed |

Above exhaustiveness ≈ 32 the improvement in RMSD is marginal and the cost grows
linearly, so 32 is a reasonable cut-off, not an arbitrary number.

> **A detail that bites:** Vina's API has `energy_range=3.0` **by default** in
> `energies()` and `write_poses()`, so asking for 20 poses silently returned
> only those within 3 kcal/mol of the best one. molechestra passes it explicitly (4.0
> in `publication`) and **warns** when Vina returns fewer poses than requested.

### 4.6 The same cofactor has many names

Reduced NADPH is `NDP` in the PDB, `NADPH` or `TPNH` in the literature and `NPH`
in Ryde's parameters. molechestra recognises all three: if the species is already
parameterised in the library under another residue name, **it adjusts the name
in the `.lib`/`.mol2` instead of parameterising it again** (parameters are per
atom type, they do not depend on the residue name).

```bash
molechestra params --list --cofactor-names   # the complete table
```

Reuse requires **charge, force field and atom count** to match, on top of the
names being the same species according to the RCSB chemical dictionary. That is
what avoids the error that matters: **the pairs that are written almost
identically and are NOT interchangeable.**

| Easily confused | But they are |
|---|---|
| `NAD` / `NAI` | NAD⁺ (oxidised) / NADH (reduced) |
| `NAP` / `NDP` | NADP⁺ (oxidised) / NADPH (reduced) |
| `FAD` / `FDA` | FAD (oxidised) / FADH₂ (reduced) |
| `FMN` / `FNR` | FMN (oxidised) / FMNH₂ (reduced) |

`NAP` does not mean "generic NADP": it is the oxidised one. And molechestra warns if
the deduced charge is not the expected one for that species, or if the reactive
atom is not the usual one (the default `C4N` belongs to NADPH; on a flavin it is
`N5`).

---

## 5. The eleven stages

`molechestra all` runs them in order. Each one is also a standalone subcommand.

| # | Stage | What it does | What it leaves |
|---|-------|--------------|----------------|
| 1 | `separate` | Copies the input structure into the work dir, splits protein and cofactor, discards waters and foreign HETATM records, computes the box centre | `input.cif`/`input.pdb`, `protein_raw.pdb`, `cof_*.pdb`, `center.json` |
| 2 | `protonate` | Protonation at a given pH with pdb2pqr, His states, disulfide bridges, AMBER names | `protein_amber_H.pdb` |
| 3 | `ligprep` | SMILES → 3D (RDKit ETKDGv3 + MMFF) and PDBQT with Meeko | `lig.sdf`, `lig_ref.pdb`, `lig.pdbqt` |
| 4 | `recprep` | Receptor in PDBQT format for the docking | `receptor.pdbqt` |
| 5 | `dock` | AutoDock Vina in the defined box | `dock_out.pdbqt`, `dock_energies.json` |
| 6 | `param` | GAFF2 parameters for the ligand **and the cofactor**, with RESP HF/6-31G(d) charges (AM1-BCC with `--am1bcc`) | `LIG.mol2/.frcmod/.lib` |
| 7 | `placepose` | Chooses the pose and places it with the topology's atom names | `LIG_pose.pdb`, `pose_table.json` |
| 8 | `assemble` | Builds the protein + cofactor + ligand complex | `complex.pdb` |
| 9 | `tleap` | Solvates, neutralises, adds salt and writes the topology | `SYS.prmtop`, `SYS.inpcrd` |
| 10 | `validate` | Checks net charge, atom count, residue counts, impossible bonds, strained bonds, geometry (D-amino acids, overlapping atoms) and that SHAKE can handle every H | `validation.json` |
| 11 | `md-inputs` | Writes the Amber `.in` files and the replica orchestrator | `md.in`, `run_replicas.sh` |

Stage 12, `run`, executes the dynamics and is **not** part of `all`: it is
invoked separately on systems that are already prepared.

### What you see in the console

Each stage opens with its number, what it does and the time, and closes with how
long it took. External tools appear as a single line (`> antechamber`), with
their duration if it went over 20 s:

```
[6/11] param - parameterise ligand, cofactor, residues and metals  (02:41)
      > antechamber
      > parmchk2
      ... small model optimisation: still running (24 min 00 s) - step 153, E = -2772.33253 Ha, max force 4.3e-05
      param finished in 2 h 03 min
```

Long calculations report every 2 minutes that they are still alive and, when it
can be read, how far they got: the optimisation step with its energy and maximum
force, or how many Hessian gradients are done. The full output of each tool is
kept in the log in `logs/` and is shown in the console with `--verbose`.
`MOLECHESTRA_HEARTBEAT=60` changes the heartbeat interval (in seconds).

Every `MOLECHESTRA_*` environment variable in this manual is also read under
its former name `MDPREP_*` (the heartbeat also as `MDPREP_LATIDO`), with a
deprecation warning; if both are set and differ, `MOLECHESTRA_*` wins.

---

## 6. Workflows

### 6.1 Protein without a cofactor (apo mode)

When there is no cofactor, the active site is searched for with fpocket:

```bash
molechestra all --no-cofactor --structure prot.pdb --smiles "..." \
  --center-on pocket --pockets 2 -o systems/apo
```

`--pockets 2` docks into the two most likely pockets and keeps the one with the
best affinity. To see the pockets before deciding:

```bash
molechestra pockets --structure prot.pdb
```

With a `.cif`/`.mmcif` the structure is converted to `pockets_input.pdb` in the work dir (it never touches `full.pdb`, which `separate` may have rebuilt with modelled loops).

> **Careful:** fpocket ranks by geometric druggability, not by function. In a
> protein that *does* have a cofactor but is run in apo mode, pocket #1 may not
> be the catalytic site. Check with `--review-pocket`.

### 6.2 Several substrates at once

They are listed in a `.smi` file (the standard format: SMILES, space, name):

```
# substrates.smi
[nH]1c2ccccc2[N@]3[C@@H]1CS[C@@H]3CS    RR
[nH]1c2ccccc2[N@]3[C@H]1CS[C@H]3CS      SS
CC(=O)Oc1ccccc1C(=O)[O-]                aspirin
```

```bash
molechestra batch --smiles-file substrates.smi \
  --structure 3ZDN.cif --chains A \
  --cofactor-resname FAD --cof-reactive N5 --center-atom N5 \
  --lig-reactive C7 --on-gaps ter \
  -o systems --run
```

It prepares one system per substrate in `systems/<name>` and, with `--run`, runs
the MD jobs **one after another**. The name is optional (missing ones are
numbered `s01`, `s02`…) and `#` starts a comment.

Three things worth knowing:

- It validates **every** SMILES before starting. If one does not parse, it
  aborts without having created a single folder and tells you which ones.
- It warns if two substrates are the same molecule written differently.
- `--continue-on-error` keeps one failing substrate from bringing down the
  batch. Without it, the batch stops with the exit code of the failure itself
  (3 if a tool failed, 4 if a validation failed, 2 if an input was missing).
- With `--config`, every system keeps its own copy (`systems/<name>/config.<ext>`).

#### Several proteins: enzyme pools and reverse docking

With `--proteins-dir` or `--proteins-file`, `batch` crosses **N proteins × M
substrates**. Reverse docking is the case of a single substrate against a panel
of enzymes.

```bash
# every structure in a folder, with the options from the command line
molechestra batch --proteins-dir enzymes/ --smiles-file substrates.smi -o pool --to dock

# or a TSV, with PER-PROTEIN options (the row beats the command line)
molechestra batch --proteins-file enzymes.tsv --smiles-file substrates.smi \
  --control benzamidine -o pool --to dock
```

```
name	structure	cofactor_resname	cof_reactive	center_on	center_residues
IRED1	5G6R.cif	NDP	C4N	cofactor
MAON	3ZDN.cif	FAD	N5	cofactor
LIPA	lipase.cif			residues	A:87,A:176
```

The TSV columns are TAB-separated. The first two are `name` and `structure`
(path relative to the TSV); the rest are molechestra options under their own names
(`cofactor_resname`, `center_on`, `chains`, `zn_water`…). An empty cell takes
the value from the command line.

- **Whatever belongs to the protein is done once.** `separate`, `protonate` and
  `recprep` run in `pool/<protein>/_protein`, and each pair
  `pool/<protein>/<substrate>` starts from a copy. With 10 enzymes × 50
  substrates that is 10 protein preparations, not 500. The cofactor, the
  modified residues and the metal sites, MCPB included, are reused from the
  library.
- **Everything is validated before starting:** structures, SMILES, column names
  and values, and the same checks as `all` (crystal waters for the docking,
  restraints, `--no-ligand`) before the protein stages run. On re-entry with
  `--from`, the protein stages also recover their arguments from `state.json`.
  `--continue-on-error` applies per pair and per protein.
- **At the end it writes the matrix:** `pool/matrix.tsv`, in long format with
  every metric, and `pool/MATRIX.md`, the proteins × substrates table.

**The warning that goes with the matrix:** the Vina score is **not** comparable
between different proteins. Every pocket has its own bias, and an enzyme with a
large apolar pocket scores better with almost any substrate. Raw affinity is
good for ranking substrates **within** one protein. To compare proteins, the
matrix carries the **rank within each protein**, the **per-protein z-score**
(with 3 substrates or more) and, with `--control NAME`, the **difference against
a common control ligand**, measured within each protein.

Verified with a pool of trypsins (3PTB, 1BJU and 1GI1, each with the box centred
on its own ligand from the TSV) × 3 inhibitors: 9 systems, with `recprep`
prepared once per protein and reused across the 9 pairs.

### 6.3 Stopping at the docking and choosing the pose by hand

The automatic criterion is a single distance: it looks at neither angles nor
contacts. When it matters, it is worth looking at the poses:

```bash
# 1) dock and stop
molechestra batch --smiles-file substrates.smi --structure 3ZDN.cif \
  --chains A --cofactor-resname FAD --center-atom N5 \
  --to dock -o systems

# 2) look at systems/<name>/dock_out.pdbqt in PyMOL, Chimera, etc.

# 3) carry on with the one you chose
molechestra all --from placepose -o systems/RR --use-pose 3 \
  --lig-reactive C7 --cof-reactive N5 [other flags]
```

`--use-pose N` fixes the pose without asking. It is the non-interactive version
of `--review-pose`, which shows the table and waits for you to choose (and is
therefore useless inside a script).

If you do not pass `--use-pose`, the automatic criterion rules: the two-step
flow is just as useful for auditing what the program chose before spending GPU
time.

### 6.4 Resuming after an error

Every stage that fails says how to continue. In general:

```bash
molechestra all --from <stage> -o systems/my_system [only the flags you change]
```

Before running anything, every run records in `state.json` what it asked each
stage of its plan for (`requested`), so a stage that **fails**, and the ones
after it that never started, keep their flags. Resuming a membrane system that
aborted in `tleap` with `molechestra all --from tleap -o X --membrane-lip-offset
1.5` keeps its `--membrane`, `--membrane-ratio`, `--replicas` and `--prod-ns`
and changes only the offset; the log says so:

```
all: tleap, validate, md-inputs did not complete in an earlier run (tleap failed): for them the
     arguments are the ones that run ASKED for (state.json 'requested', F496), not those of an older completed run.
```

That request is the **last** thing asked for: if `tleap` once completed as a
water box and a later `--membrane` attempt failed, re-entering repeats the
membrane. A `state.json` written before 2026-12-06 has no `requested`: for a
stage with nothing recorded the log warns (`no arguments recorded in state.json
for tleap ...`), and you have to repeat the flags of the attempt that failed.

A request that did not complete also **blocks the stages that read from it**
when it is not going to run again: after that failed `--membrane` attempt,
`molechestra md-inputs -o X` on its own aborts (exit 2) instead of writing inputs
for the older water-box topology; the message tells you to resume from
`tleap`. The flip side: once a request is recorded, the work dir cannot go back
to the system that completed before it by re-entering (a value such as
`--membrane` cannot be "un-passed", like the switches below); for that, prepare
it again in a new `-o`.

With `--skip-existing`, stages whose result is still valid are skipped: it is
not enough for the file to exist, it has to have the same content and to have
been produced with the same arguments. On top of that, if a stage is redone,
the ones that read what it writes are redone as well, even if their outputs are
still intact: changing `--ph` redoes `protonate` and with it `recprep`, `dock`,
`param` and everything that follows; changing the docking does not repeat
`param`; a new SMILES does not touch the receptor. This also holds if the stage
was redone in another run (a standalone `molechestra dock`, say). The log says which
one is re-run and why:

```
skip-existing: 'dock' is re-run because 'recprep', which it depends on, was redone afterwards.
```

The same goes for the input structure: what is compared is the **content**, not
the path. If you re-enter with a `--structure` that has the same name but has
changed (you downloaded it again, you edited it by hand), `separate` is re-run
and with it everything that depends on it:

```
skip-existing: 'separate' is re-run because the input structure is not the same
one the system was built with (the content changed, not the path).
```

**You do not need to repeat the flags of the previous stages.** When you enter
with `--from`, molechestra recovers them from `state.json` and says so:

```
all: reusing the arguments this system already ran with:
     --chains A; --hmr; --ntwprt auto; --on-gaps model; --structure ../3ZDN.cif
all: (they come from state.json; any flag you pass on the command line wins)
```

**Read that line**: it is how you check that the system will be rebuilt like the
original (a forgotten flag, such as `--on-gaps`, changes the system without
anything failing). Only what you did **not** pass on the command line is filled
in.

The order is always the same: **command-line flags > what the system already
ran with (`state.json`) > `--config` > parameter library (`--cofactor`) >
defaults**. So a `--config` you pass when re-entering does not change what the
system was built with; when it disagrees, molechestra keeps the `state.json` value
and says so with a warning (`state.json wins over --config ...`). To change a
value, pass it as a flag. A `--cofactor` typed on the command line counts as a
flag: what it fills in from the library is not replaced by `state.json`. With
`-v` the log lists where each value that was not typed came from
(`precedence: --salt-mM = 100.0  <- state.json`).

**The `--config` file is checked before anything runs.** Its keys are option
names with underscores (`--salt-mM` → `salt_mM`). A key that is not an molechestra
option aborts with exit 2 and a suggestion (`on_gap (did you mean
'on_gaps'?)`); so does a value that the option does not accept (a number that
is not a number, a value outside the allowed choices). A key that belongs to
another subcommand (one file shared by `all` and `analyze`) is not an error: it
is not used, and the log says so (`--config: not used by 'all' ...`). A yes/no
switch (`hmr: true`) turns the flag on. In YAML, quote values such as `off` or
`no` (`on_gaps: 'off'`): unquoted, YAML reads them as booleans and molechestra
aborts saying so. The values recovered from `state.json` and the per-protein
columns of a pool TSV go through the same check.

The ligand resname (`--resname`) and `--system-name` are remembered too, so
`molechestra md-inputs -o systems/X` finds `X`'s own `SUB.lib` / `MYSYS.prmtop`
without repeating them.

If `state.json` cannot be read (a truncated or hand-broken JSON), molechestra **stops**: it keeps the file as `state.json.corrupt.<timestamp>` and asks you to repair or restore it. Starting from a clean state would overwrite the history of the stages already done. `state.json` is always written atomically (a temporary file plus a rename), so a run that is killed mid-save leaves the previous one whole.

The same holds for **a single stage**: `molechestra md-inputs -o systems/X` (with no
other flags) regenerates the inputs with the arguments that stage already ran
with — chunks, `ntwprt`, HMR — and says so with the same line (`md-inputs:
reusing...`).

One detail worth knowing: a switch-type flag (`--hmr`, `--gamd`) is inherited
**on**, but there is no way to turn it off by re-entering — argparse cannot
distinguish "I did not pass it" from "I passed it off". For that, prepare the
system from scratch.

### 6.5 The protein alone, with no ligand: `--no-ligand`

To simulate the protein (with its cofactor, if it has one) without any ligand:
an apoprotein, a substrate-free control, or a protein against NMR observables.

```bash
molechestra all --no-ligand --no-cofactor --structure 1UBQ.cif --chains A \
  -o systems/1UBQ
```

The flag is explicit on purpose: without `--smiles` and without `--no-ligand`,
`molechestra all` aborts before running anything ("the ligand is missing"), so that a
forgotten SMILES does not end up as an MD run without a ligand.

What changes in each stage:

| Stage | With `--no-ligand` |
|-------|--------------------|
| `separate` | Does not compute the box centre and does not run fpocket. If you want a site (for `--keep-waters site`, say), pass `--center-on` or `--center-xyz` |
| `ligprep`, `recprep`, `dock`, `placepose` | Skipped. The log says so ("stage skipped, system without ligand") and `state.json` records it in `meta.skipped_stages` |
| `param` | Parameterises what is not the ligand: cofactor, modified amino acids and MCPB sites |
| `assemble` | Protein (+ cofactor, ions and kept waters), without `LIG` |
| `tleap` | Does not load `LIG.lib` or `LIG.frcmod` |
| `validate` | Requires **zero** `LIG` residues |
| `md-inputs` | As always: the restraints go on everything that is not water or salt ions (plus the O of the kept crystal waters) |

The mode is recorded in `state.json` (`meta.no_ligand`): re-entering with
`--from` or with a single stage does not require repeating the flag. Switching
from one mode to the other is a different system: `--no-ligand` together with
`--smiles` (including when one of the two comes from `state.json`) aborts;
prepare the other one in a new `-o`.

These abort before touching anything, because they require a ligand: `--smiles`,
`--reaction`, `--catalytic-residue`, `--lig-reactive`, `--ref-pdb`, `--charge`,
`--n-lig-copies` (≥ 1), `--use-pose`, `--review-pose` and `--select-by`; also
`--smiles` on an `-o` that was already built without a ligand. The docking
parameters (`--exhaustiveness`, `--dock-preset`, …), `--cof-reactive` and
`--center-atom` change nothing and you are told they are ignored (the box and
fpocket ones are used if you passed `--center-on`). `--n-lig-copies 0` without
`--no-ligand` aborts and suggests the flag.

For the analysis side, see §8 ("Systems without a ligand").

### 6.5.1 The ligand is already in the structure: `--lig-in-str`

A crystal with its ligand bound, or a complex docked beforehand with another
program: the pose is already known. `--lig-in-str RESNAME` takes the copy of
residue `RESNAME` in the input structure as the pose, skips the docking and
goes on to parameterisation and MD preparation.

```bash
# trypsin with its co-crystallised benzamidine (PDB 3PTB), the amidinium (+1)
molechestra all --structure 3PTB.cif --lig-in-str BEN \
  --smiles 'NC(=[NH2+])c1ccccc1' --keep-ions -o systems/3PTB_BEN
```

**Only the coordinates come from the file.** The coordinates of the heavy
atoms are kept exactly; bond orders, formal charge and hydrogens never come
from the geometry (a PDB does not carry them). The chemistry comes, in this
order:

1. `--smiles`, if you pass it. It **always wins**, even if `RESNAME` is a
   known CCD code.
2. Without `--smiles`, the definition of `RESNAME` in the wwPDB Chemical
   Component Dictionary (CCD), hydrogens included: the one the RCSB `.cif`
   carries, or else the component file downloaded once from
   `files.rcsb.org/ligands/download/RESNAME.cif` into `<work>/ccd/`. If the
   download fails you are told, and you can put that file there by hand.
   **Read the warning it prints**: the CCD protonation is that of the ideal
   component (usually the neutral molecule), not necessarily the species at
   the pH of the run. Benzamidine is the textbook case: the CCD `BEN` is
   neutral, and at pH 7.4 the amidine is protonated. If the species is not
   the one you want, pass `--smiles`. The R/S and E/Z the CCD declares are
   kept, and the definition is only used if it reproduces its own formula
   (number of H and net charge).
3. Without `--smiles` and without a CCD definition (a docking output whose
   residue is called `UNL`, say), `separate` first reads the ligand and then
   asks for the SMILES at the terminal, showing what it read (copy, number of
   heavy atoms, formula). Without a terminal (`nohup`, a queue) it stops with
   that same information and the flag to add.

The heavy atoms of the file must be **exactly** those of the chemistry (same
elements, same count, same connectivity); otherwise it aborts, in `separate`,
before the protonation and the charges. Typical causes: atoms missing from the
density, or a generic docking name (`LIG`, `UNL`…) that happens to be another
CCD component. The hydrogens the file may carry (a docking output) are
dropped and rebuilt from the chemistry; their positions are RDKit's and the
minimisation relaxes them. A stereocentre the SMILES leaves unspecified takes
the configuration of the structure (you are told, and the SMILES used from
then on carries it); one specified differently from the structure aborts,
because that pose cannot be that molecule. Where the molecule is symmetric
and the same H can go on either of two atoms (the two O of a COOH, the two N
of a neutral amidine), the geometry decides: the double bond goes on the
shorter bond, and you are told which atom got the H. If the file carried H
and their number differs from the chemistry's (a pose docked as another
species), you are warned.

**The file has to say which element each atom is.** molechestra reads the element
from the element column (77-78) of the PDB, and from the first letter of the
atom name only when that column is empty (that guess is wrong for `Cl`, `Br`,
`Zn`…, so you are warned when the column is blank). A file that comes from a
**pdbqt** has AutoDock atom types instead of elements: in the pdbqt the type
sits at columns 78-79, so renaming it to `.pdb` leaves the `A` of every
aromatic carbon in the element column, and a converter that copies the type
one column to the left brings in `HD` (polar hydrogen, neither `H` nor `D`),
`OA`/`NA`/`SA` (the H-bond accepting O/N/S; `NA` read as an element is
sodium). Either way molechestra stops and says the file comes from a pdbqt. The
way out is to convert the pose with Open Babel, which writes the chemical
elements:

```bash
obabel -ipdbqt pose.pdbqt -opdb -O pose.pdb
```

Any other symbol that is not a chemical element stops the run too, naming the
atoms. Deuterium (`D`, a neutron structure) is accepted: it goes out with the
other hydrogens and comes back as H, and you are warned that **the isotope is
not kept** — the force field and the prmtop use the mass of hydrogen, and the
D positions, which in a neutron structure are experimental, are replaced by
the ones RDKit builds, so such a system does not reproduce a deuteration
experiment.

What changes in each stage:

| Stage | With `--lig-in-str` |
|-------|---------------------|
| `separate` | Writes the heavy atoms of the chosen copy to `lig_struct_raw.pdb` (every copy of the resname leaves the receptor), resolves the chemistry and checks it against them. The site is the ligand (`--center-on ligand` by default), so fpocket is not run |
| `ligprep` | Builds the SMILES conformer for the charges, as always, and writes `lig_struct.sdf`: the chemistry on the structure's heavy atoms. No docking PDBQT (meeko is not needed) |
| `recprep`, `dock` | Skipped: the log says so and `state.json` records it in `meta.skipped_stages` |
| `param` | As always (RESP by default), on the SMILES conformer, not on the crystal geometry: the same molecule gets the same charges whether its pose was docked or read |
| `placepose` | The pose is `lig_struct.sdf`, written with the atom names of the `.lib`; it checks, **atom by atom and by name**, that every heavy atom of `LIG_pose.pdb` sits on the atom of the structure it came from (0.001 Å, the 3 decimals of the PDB format). The abort names the atom of the file and how far away it was written |
| `assemble` … `md-inputs` | As always |

Several copies of the resname (one per chain, typically): choose one with
`--ligand-ref-copy CHAIN[:RESID]`; without it, it aborts listing them. The
other copies are dropped. Alternate conformations of the ligand follow the
same rule as the protein (the one with the highest occupancy), with a warning
saying which one was kept (and that the choice is arbitrary if they tie); a
ligand with partial occupancy is warned too. If the conformation that wins
does **not** have every atom of the residue, the missing ones are taken from
the other one (the general rule, so as not to leave a residue incomplete) and
the resulting pose is a **mixture that does not exist in the crystal**: that
is warned loudly, recorded, and said in `methods`. For a ligand it is worth
avoiding: keep one complete conformation in the input file. A ligand that the file declares covalently bound to
the protein (`_struct_conn` covale, or `LINK` to a non-metal) aborts: that is
out of scope (covalent bonds are handled only for the catalogued cofactors,
`molechestra params --covalent`).

These abort, because they need a docking: `--extra-ligand`, `--use-pose`,
`--review-pose`, `--select-by`, `--flex-residues`, `--n-lig-copies` other than
1, `--no-ligand`, a `--cofactor-resname` or a `--ligand-ref-resname` that is
not the same residue; also the `redock`, `crossdock`, `modes` and `batch`
subcommands on such a system. The docking parameters (`--exhaustiveness`,
`--dock-preset`, `--dock-waters`…) are ignored, and you are told.

`state.json` records where the pose came from (`separate.extra.lig_in_str`:
resname, copy, number of heavy atoms, formula, md5 of `lig_struct_raw.pdb`,
alternate conformations, mean occupancy, hydrogens and deuteriums dropped)
and where the chemistry came from
(`meta.ligand_chemistry`: `smiles`, `ccd` with file, date and md5, or
`interactive`). `methods` says there was no docking, which alternate
conformation was simulated and with what mean occupancy (and that keeping the
first one is arbitrary when they tie) and, for the CCD, that its
protonation is the ideal component's. In `analyze`, `--ref <system>.inpcrd`
measures the ligand RMSD against the structure's pose (the default
reference, `mini3.rst`, is already minimised).

---

### 6.6 Membrane protein: `--membrane`

A membrane protein solvated in a water box is the wrong system: the
transmembrane helices end up exposed to the solvent and fall apart. With
`--membrane`, molechestra embeds the complex in a **lipid bilayer** instead of a
water box.

```bash
molechestra all --structure 1AFO.pdb --no-cofactor --no-ligand \
  --membrane POPC -o systems/1AFO_memb
```

A mixture also takes the ratio, in the same order:

```bash
molechestra all ... --membrane POPC:CHL1 --membrane-ratio 9:1
```

The ratio is **not guessed**: with more than one lipid and no
`--membrane-ratio`, molechestra aborts.

**Which lipids are accepted** depends on your AmberTools installation, so the
list comes from the binary itself and not from a copy of ours:

```bash
packmol-memgen --available_lipids          # the normal ones
packmol-memgen --available_lipids_all      # including the experimental ones
```

A name that installation does not know aborts in the *preflight*, before
orienting the protein and packing half a bilayer (which is minutes of machine
time).

#### What `--membrane` decides for you, and why

These three things are **not** molechestra's choices: they are the protocol the
force field was published and validated with.

| What | Value | Why |
|------|-------|-----|
| Lipid force field | **Lipid21** | AMBER gives it as the recommended one and it is what AmberTools 22 onwards ships |
| Water model | **TIP3P** by default; another one only with `--membrane-allow-unvalidated-water` | Lipid21 was parameterised and validated with TIP3P. The 20 bilayers the area per lipid, the thickness and the NMR order parameters were measured on are all with TIP3P: with another water you are running something nobody validated (see "Another water model" below) |
| Barostat | **semi-isotropic (`ntp=3`)** with **`csurften=3, gamma_ten=0.0, ninterface=2`** | Couples *x* and *y* and leaves *z* free. With the `ntp=1` of the rest of the pipeline the box scales equally along the three axes and the bilayer deforms. This is not about efficiency: it is a different system. pmemd only accepts `ntp=3` with constant surface tension (Amber 26 manual, §23.6.8): interfaces in the *xy* plane, zero surface tension (the default) and two interfaces (the default for a bilayer) |
| Barostat type | **Berendsen**, the other way round from the rest of molechestra | The Lipid21 paper ran the 20 lipid types with both and measured that Monte Carlo depresses the area per lipid by 3.78 Å² on average. This is the only place in molechestra where the general default is reversed |

If you still want Monte Carlo, `--barostat mc` is respected and the log reminds
you of the measured number.

Source for all of the above: Dickson, C. J.; Walker, R. C.; Gould, I. R.
*Lipid21: Complex Lipid Membrane Simulations with AMBER.* J. Chem. Theory
Comput. **2022**, 18, 1726-1736.
[doi:10.1021/acs.jctc.1c01217](https://doi.org/10.1021/acs.jctc.1c01217)

#### Another water model (unvalidated, opt-in)

`--water spce|tip4pew|opc|opc3` with `--membrane` aborts unless you also pass
`--membrane-allow-unvalidated-water`. With it, the run goes on and says that
the combination is **not validated** in the log, in `validation.json`
(`membrane_water_warning`) and in the methods text. The water is set by the
`tleap` stage (`leaprc.water.<model>` and the ion set of that model, the same
pairing as a water box: Joung-Cheatham for SPC/E and TIP4P-Ew, Li/Merz 12-6 for
OPC and OPC3). packmol-memgen always packs its own 3-site water template; its
`--ffwat` only matters for its own `--parametrize`, which molechestra does not use.
Models packmol-memgen knows but molechestra has no ion set for (tip4pd, spceb, fb3)
are refused. With OPC or OPC3 the ions are Li/Merz 12-6, not Joung-Cheatham, and the
warning for an entirely anionic bilayer says so (the Lipid21 measurement it
quotes was made with Joung-Cheatham ions).

Lipid17 is not offered: AmberTools 26 keeps it among the retired force fields
(`dat/leap/cmd/oldff/`) and the Amber lipid page calls Lipid21 "the latest and
recommended lipid force field" (ANALISIS F666).

#### Fixed box and time limit

- **`--membrane-dims X Y Z`** (packmol-memgen `--dims`): the box is the one you
  give, in Å, instead of solute + `--membrane-dist`; the lipids are counted on
  X × Y. It cannot go with `--membrane-dist`, `--membrane-dist-wat`,
  `--membrane-count` or `--membrane-lip-offset` (with a fixed box
  packmol-memgen does not size anything from the distances, with exact lipid
  numbers it does not take the fixed-box path, and the lipid offset widens the
  box beyond X × Y while diluting the bilayer). After `tleap`, molechestra aborts
  if, on any axis, the box minus the extent of the solute is less than the
  10 Å cutoff of the membrane MD: the solute would interact with its own
  periodic image, and the packing contact check cannot see that. In *x* and
  *y* the extent is taken for any rotation of the protein about *z*. It is a
  check on the starting structure: the semi-isotropic barostat can still
  shrink *xy* later (ANALISIS F667).
- **`--membrane-time-limit HOURS`**: packmol-memgen runs under `timeout`; if it
  has not finished, the stage fails and says so. Default: no limit (F668).

Not exposed, because they break checks that come after the packing (two
leaflets, flat bilayer in *xy*, salt over water only): curvature, double
bilayers with a charge imbalance (CompEL) and solvent mixtures. What each would
need is in ANALISIS F669.

#### Anionic bilayers: a warning worth reading

molechestra uses Joung-Cheatham ions. For an **entirely anionic** bilayer (only
POPS, POPG, POPA…) that is measured to be bad: with JC parameters those
bilayers condense below the experimental area per lipid, and the paper
recommends K⁺ with Åqvist/ff99 parameters. molechestra **warns and does not change
the ion model on its own**: the decision is yours.

The warning is not only logged: it is kept in `state.json` (`fully_anionic`)
and `molechestra methods` declares it, naming the salt that was really used
(`--salt-cation`/`--salt-anion`, not always "NaCl") and the scope of the
measurement. The paper saw the condensation with K⁺, Na⁺ **or** Ca²⁺
counterions and JC parameters, so passing `--salt-cation K+` does not make the
warning go away: what it recommends is K⁺ with **Åqvist/ff99** parameters,
which molechestra does not apply on its own (ANALISIS F393).

The warning does **not** fire when there is a zwitterionic phospholipid to
buffer it (`POPC:POPG 4:1`, for example), because that case is also measured:
1 µs of POPC and DMPC with 0.15 M NaCl and JC reproduces the experimental area
per lipid.

#### Orienting the protein in the membrane

`--membrane-orient` chooses how the protein is placed in the membrane:

| Value | What happens |
|---|---|
| `ppm3` (default) | molechestra runs PPM 3.0 (AmberTools' `immers`, the method behind OPM) on the complex, takes only the rigid move from its output and applies it to the **whole** complex (ligand, cofactor and hydrogens included); packmol-memgen then packs it as pre-oriented. |
| `memembed` | MEMEMBED in `pymemembed`, packmol-memgen's own Python implementation of it (AmberTools 26; the C++ binary is not used). molechestra runs it itself with its genetic algorithm **seeded** (seed 42, one thread), because packmol-memgen has no option to seed it: the same input with the same software gives the same orientation and the same lipids per leaflet (between different machines it has not been tested). Then, as with `ppm3`, it applies the rigid move to the whole complex and packmol-memgen packs it as pre-oriented. The call is the one packmol-memgen would make (`--keepligs`, `--mem_opt 3`, no `--barrel`, see below). Its input carries the same parent residue names as PPM3's (HID/HIE/HIP as HIS, CYX/CYM as CYS, ASH as ASP, GLH as GLU, LYN as LYS, ZAFF units as their parent): pymemembed scores only the 20 standard residue names and skips any other; residues still outside them are named in the log. |
| `preoriented` | the structure **already** comes in the membrane frame (typically downloaded from [OPM/PPM](https://opm.phar.umich.edu/)) and is not moved. `--membrane-preoriented` is the same thing. |

If `--membrane-preoriented` (for example inherited from an earlier run) meets
an explicit `--membrane-orient memembed|ppm3`, the explicit method wins and a
WARNING says so.

**Why PPM3 is the default.** On molechestra's own benchmark (`tools/bench_orient/`:
36 transmembrane entries of OPM in four strata, 33 of them crossing OPM's
slab, each given to both methods from a random rotation), PPM3 placed 30 of 33
within 5° of OPM (median 0.8°) and pymemembed 11 of 33 (median 12°); PPM3 was
closer in 31 of 33 pairs. Those numbers are for OPM's own atoms. Through the
input molechestra really gives PPM3 (side chains that OPM's file lacks rebuilt and
His/Asn/Gln flipped by pdb2pqr), PPM3 placed 26 of 33 within 5° of OPM
(median 1.5°) and was still closer to OPM than pymemembed in 29 of 33 pairs
(F820). Two things do not depend on OPM being computed with
PPM itself: β-barrels (pymemembed without `--barrel` left 6 of 8 more than 70°
away; PPM3 all 8 within 3.6°) and the dependence on chance (pymemembed is a
genetic algorithm: the same entry with three seeds differed by a median of 5.4°
and up to 83°; molechestra fixes the seed, so a repeated run gives the same
orientation, but another seed can give another one; PPM3 gave the same answer
on the same input in the 4 entries repeated).
For α-helical proteins the agreement is agreement with the community's
reference, not proof that PPM3 is closer to reality. With `memembed` the log
says that the orientation is one draw of a seeded stochastic search and, if OPM
classifies the entry as a β-barrel,
a WARNING says what that did in the benchmark. PPM3's binary is checked before
anything is packed; without it the stage stops and names
`--membrane-orient memembed` as the alternative.

**A limit of PPM3.** In a minority of structures where PPM3 ends up depends on
where the structure starts: from two random starting rotations, 31 of the 36
entries stayed within 5°, and five did not (two of them far: 2L5B by 52° and
8F6K by 66°, the latter with PPM3's lower energy on the placement far from
OPM, so keeping the lowest energy of several starts would not fix it). molechestra
runs PPM3 once from the input as it is. The safeguard is the comparison with
OPM below, the only way to detect it, which reports and does not correct, and
only exists when the structure is in OPM; `methods` says so.

**Systems built before PPM3 became the default.** A system keeps the method
it was oriented with (the method, not the exact orientation: a bilayer packed
before molechestra seeded MEMEMBED was oriented unseeded by packmol-memgen, and
repacking it now gives the seeded orientation, which need not be the same one): re-running `tleap` (or `all --from`) on a work dir whose
bilayer was oriented with MEMEMBED keeps MEMEMBED, takes it from `state.json`
(`stages.tleap.extra.orientation_method`, or MEMEMBED for a bilayer built
before that key existed) and says so with a WARNING; that inherited value does
not count as a change under `--skip-existing`. Pass `--membrane-orient ppm3`
to re-orient it, which repacks the bilayer.

The same holds for a bilayer oriented with MEMEMBED before its input carried
the parent residue names (F910): repacking it with seed 42 can give another
orientation if the protein has HID/HIE/HIP, CYX/CYM, ASH, GLH, LYN or ZAFF
units. Such systems are recognised by `stages.tleap.extra.memembed` having no
`memembed_renamed` key.

**Which side the N-terminus goes to** is `--membrane-nter in|out`
(packmol-memgen's own `--n_ter`): `in` puts it **down**, at −*z*, and `out`
up. The default is `in`, which is packmol-memgen's and what molechestra was
building before the flag existed. The side reaches whichever program orients
(molechestra's seeded pymemembed, or the PPM3 deck molechestra writes); with
`--membrane-orient preoriented` nobody orients and the flag means nothing (a
WARNING says so if you pass it anyway). In an **asymmetric** bilayer the lower
leaflet (−*z*) is the **first** group of `--membrane`, before the `//`, so
`in` puts the N-terminus facing that one.

molechestra cannot know the topology of your protein: which face looks at the
cytoplasm is biology, not geometry. What it does is compare. For an entry in
OPM it asks OPM's API for the entry's topology (`topology_show_in`: the side of
the N-terminus of one subunit, `topology_subunit`, as OPM's page shows it,
"N terminus cytoplasmic side" or "extracellular side" for a plasma membrane);
without the API, some OPM files declare it in a `REMARK OPM in|out …` line
(1AFO is one of them). OPM's `in` is the −*z* side of its own coordinates, the
same convention as `--n_ter` (checked on the 33 benchmark entries for which
OPM names a topology subunit). If OPM says the other side and you asked for nothing, a WARNING names
`--membrane-nter <side>` and **nothing is changed**: OPM's side is never
applied on its own, because the same command would then build different
systems with and without network, and because OPM's topology is that of
**one** subunit while `--membrane-nter` acts on the **first** residue of your
structure. When that is another chain the two are not compared (it happened in
3 of those 33 entries, and in all three the first chain's N-terminus was on
the other side). The WARNING is only for
an **asymmetric** bilayer, where the two leaflets differ: in a symmetric one
turning the protein over is a 180° rotation of the whole box, the same
system, and it is a log line (the same rule F650 uses for "the other way
up"). If you chose the side yourself the log only records the difference.
The comparison is about what was **asked for**; whether the structure ended
up that way is the OPM comparison below. The `REMARK` line is rare (4 of
600 OPM entries scanned, plus 1AFO and 2KS1: six known, three `in` and three
`out`, all six agreeing with OPM's API), which is why the API is asked first.

**In an asymmetric bilayer, an unverified side is always a WARNING.** When
nothing checked which face looks at which leaflet (the input is not in OPM,
there is no network, `--membrane-opm off`, or the placement could not be
compared, or the normals are near perpendicular), molechestra says so: with `in`
forced, 12 of the 33 benchmark entries that cross OPM's slab came out the
other way up with respect to OPM (the GPCRs among them, whose
N-terminus is extracellular). Check the topology yourself (OPM, UniProt's
"Topological domain") and set `--membrane-nter`. The `methods` text says it too.
The side used, OPM's, where OPM's came from and whether they agree go to
`state.json` (`stages.tleap.extra.n_ter` and `orientation_check.opm.n_ter`,
`opm_n_ter`, `opm_n_ter_source`, `opm_topology_subunit`, `n_ter_matches_opm`,
`side_verified`; OPM's answer is cached as `opm_<id>_api.json`) and the
`methods` text says which option was used.

Why PPM3 runs separately: its output file keeps only the residues of its own
library and no hydrogens, so packing that file (packmol-memgen's own `--ppm`)
would drop the ligand and the cofactor. The rigid move is accepted only if
PPM3's output is an exact copy of the complex up to the three decimals of a
PDB file (fit RMSD ≤ 0.01 Å, the same limit as ProPrep); otherwise molechestra
stops. PPM3's input carries the residue names of its own library: HID, HIE
and HIP go in as HIS, CYX and CYM as CYS, ASH as ASP, GLH as GLU and LYN as
LYS, and the ZAFF units of a bonded Zn site as their parent residue (PPM3
ionises Asp, Glu, Lys and Arg itself and treats His and Cys as neutral); the
system keeps its AMBER names. Residues the library does not have (caps,
phosphorylated residues, MCPB units) are named in the log. PPM3 is run with the N-terminus side of `--membrane-nter` (`in` by
default, packmol-memgen's); which way up that leaves the protein is what the
OPM comparison below reports. The
files are in `ppm3_orient/` of the work dir and the script in
`scripts/membrane_ppm3.sh`.

After packing, the `tleap` stage runs two checks on the orientation that was
used. Both **only report**, to the log and to
`stages.tleap.extra.orientation_check` of `state.json`; neither changes nor
stops the build.

- **Does the protein cross the membrane?** The midplane is the midpoint of the
  mean planes of the head phosphorus atoms of the two leaflets, and each
  leaflet is the slab from the midplane to its phosphorus plane. If the solute
  has heavy atoms in one leaflet and none in the other (or in neither), a
  WARNING says so. For a transmembrane protein that means the orientation
  failed; for a peripheral or monotopic protein it is expected.
- **How far is it from OPM?** When the input is a PDB entry that OPM holds,
  the placement is compared with OPM's: the angle between the two membrane
  normals, the depth of the protein centre along the normal in each, and
  whether the protein is the other way up (a WARNING in an asymmetric
  bilayer, where it matters: packmol-memgen puts the **first** group of
  `--membrane` in the **lower** leaflet, at −*z*; a log line in a symmetric
  one). The fit RMSD between the two files is printed too: OPM's file is not
  always an exact copy of the deposited model (1AFO: 1.1 Å), and a large RMSD
  means OPM holds another model or conformation, which makes the angle less
  meaningful. The two frames do not share the same zero: here it is the
  midpoint of the phosphate planes, in OPM the centre of the hydrophobic
  slab. The atoms are paired
  through `full.pdb`, so renumbering does not matter; a structure moved or
  remodelled since it was loaded is reported as not comparable. The angle
  raises a WARNING above **5°** when the paired atoms, as OPM places them,
  reach both of OPM's boundary planes. 5° is the bound OPM's authors give for
  the **scalar** tilt of a transmembrane protein between different
  structures of the same protein (Lomize et al., Nucleic Acids Res. 2012,
  doi 10.1093/nar/gkr703; the paper states no n). molechestra applies it to the
  angle between the normals, which is at least the tilt difference because
  it also counts the azimuthal rotation: the warning comes earlier than the
  source's bound, never later. Look at the placement (or, if it was
  oriented with `memembed`, try `ppm3`); it never stops the build. When the paired atoms
  do not reach both planes there is no alarm, and the log says how many
  atoms were paired: that is what a peripheral protein looks like (the same
  paper gives up to 50° for those), but also a pairing that covers only one
  domain or a short or very tilted TM peptide. The depth is only reported:
  no published number bounds the depth of the protein centre. The verdict,
  the 5° and its source go to `state.json` (`tilt_alarm`, `tilt_alarm_deg`,
  `tilt_alarm_source`, `paired_span_both_planes`, `paired_atoms`,
  `solute_heavy_atoms`).

`--membrane-opm` controls the second check: `auto` (the default) takes the
PDB ID from the input and downloads OPM's file once into the work dir
(`opm_<id>.pdb`, reused afterwards); an ID uses that entry; a path to an OPM
file checks offline; `off` skips it. No connection, or an entry OPM does not
have, is one line in the log. An OPM file used as the input structure carries
no `HEADER`, so `auto` finds no ID: pass it with `--membrane-opm ID`. The URL
or path and the SHA-256 of the OPM file used are recorded in `state.json`. Changing `--membrane-opm` does not repack the
bilayer.

The two box geometry flags are `--membrane-dist` (minimum distance from the
solute to the edge, in Å) and `--membrane-dist-wat` (thickness of the water
layer above the membrane along *z*). Without them, packmol-memgen's defaults
apply.

#### Counterions and salt

A membrane gets the same salt as a water box: neutralising counterions **plus**
N = round(`--salt-mM` × waters / 55500) pairs of `--salt-cation`/`--salt-anion`
(150 mM NaCl by default). packmol-memgen packs the lipids, the water and only
the counterions; then the `tleap` stage counts the packed waters and puts each
ion of the pairs on the oxygen of a water chosen with the fixed seed (the
water is removed), the same rule as in a water box. `salt_placement.json`
records the waters counted, the pairs and where each ion went. packmol-memgen's
own `--salt` is not used: it counts the counterions **inside** the
concentration, so an anionic bilayer ended up with little or no background
salt.

The water layer (`--membrane-dist-wat`) sets how many waters there are, and so
how many pairs: the concentration counted over waters does not depend on it.

#### If the packing leaves overlapping atoms

PACKMOL **writes the PDB anyway when it does not reach its tolerance**. molechestra
does not believe its verdict: it **measures the coordinates** of the packed PDB
and aborts if there are heavy atoms of different molecules closer than 1.5 Å,
which is the same cut-off `validate` would reject it with later. No
minimisation separates two oxygens that ended up 0.6 Å apart.

The check runs twice: on the packed PDB alone, before tleap (only pairs inside
the cell), and again after tleap with the box the prmtop really has, using the
minimum-image convention, so two molecules facing each other across a face of
the box also count. Same cut-off, same abort, same advice below.

**What the error advises: `--membrane-lip-offset 1.2 --membrane-nloop 200`.**
On 1AFO in `POPC:CHL1//POPC:POPE:POPS` it is the lowest offset measured to pack
clean (no pair below 1.5 Å, worst contact 1.97 Å; offset 1.5 with nloop 200 also
did). With the default offset 1.0 on the same system, none of the variants
measured cleared the overlaps (one packing per variant, so n = 1 each;
`--membrane-dist` was not tried):

| offset 1.0 plus | pairs < 1.5 Å | worst contact |
|---|---|---|
| `--membrane-nloop 200` | 26 | 0.76 Å |
| `--membrane-pbc` | 46 | 0.55 Å |
| `--membrane-pbc --membrane-nloop 200` | 62 | 0.53 Å |
| packmol-memgen `--short_penalty`, nloop 200 | 43 (456 with the minimum image, worst 0.18 Å) | 0.46 Å |
| packmol-memgen `--short_penalty`, `--membrane-pbc` | 86 | 0.32 Å |

Offset 1.2 with nloop 20 also left 8 pairs on that system, so the two options
go together. The offset dilutes the bilayer (below). On that system the box
kept shrinking through the restrained equilibration, the bilayer stage
(`--membrane-eq-ns`) and production (*x* 109 → 90 Å by eq5; *x*/*y* area 8141 →
7888 → 7825 Å², one run), and `analyze` found no plateau after 5 + 2 ns (see
"Did the bilayer reach a plateau?"): the starting area is not an equilibrium
one. Read that check before using the trajectory. Nothing is promised
for another composition: if the packing still overlaps, the other levers are

- **`--membrane-nloop N`**: more PACKMOL loops per molecule (packmol-memgen
  uses 20; molechestra passes 5×N as `--nloop_all`, the binary's own ratio).
  Measured on 1AFO in `POPC:CHL1//POPC:POPE:POPS` packed with
  `--membrane-lip-offset 1.5`: nloop 200 left no pair below 1.5 Å where 20
  left one. On 1AFO + POPC with no offset, 200 did not help (the violation
  stayed the same, oscillating). It is not a guarantee.
- **`--membrane-pbc`**: packmol-memgen's `--pbc`, so PACKMOL also keeps its
  tolerance across the box edge. The Amber 26 manual presents it as "a first
  approach" and says "It has been observed that considering PBC can make
  better packing results, so consider testing it for you systems". On the
  asymmetric 1AFO bilayer above it did not clear the overlaps. The box is
  read from its `pbc` line (packmol-memgen writes no `inside box` in that
  mode). It cannot go with `--membrane-lip-offset` (with `--pbc` the offset
  has no effect, so molechestra aborts instead of ignoring it).
- `--membrane-dist` enlarges the whole box.

```bash
molechestra all ... --membrane POPC:CHL1//POPC:POPE:POPS --membrane-lip-offset 1.2 --membrane-nloop 200
```

On 1AFO + POPC, offset 1.2 (without nloop 200) packed clean with a fixed
70 × 70 × 95 Å box (a combination refused today) and, without that box and
with the reoriented build, left 5 pairs below 1.5 Å (worst 0.96 Å). One
packing each; the cause is not measured.

**With `--membrane-dims` the advice is different**, because the offset and
`--membrane-dist` cannot go with a fixed box. The error says that the measured
lever needs dropping `--membrane-dims`; that with the box fixed what is left
is raising `--membrane-nloop`; and that `--membrane-pbc` can go with
`--membrane-dims`, but on 1AFO + POPC with `--membrane-dims 84 84 95
--membrane-pbc` it left 58 pairs below 1.5 Å (worst 0.60 Å, one packing). If
the run already used `--membrane-pbc`, the error says so.

**`--membrane-lip-offset F` dilutes the system.** packmol-memgen (AmberTools
26) places the lipids on F times the *x*/*y* side of the box it sized, while
the water stays in the un-enlarged square, so the area per lipid starts F²
times larger. With `--membrane-ratio` it counts the lipids on the un-enlarged
area. Measured on 1AFO in `POPC:CHL1//POPC:POPE:POPS`: with 1.2, 1.3, 1.5 and
1.8 the four systems had the same 255 lipids and about 11 000 waters, and the
box went from 106 to 160 Å in *x*/*y*; with 1.8 the equilibration could not be
completed. It does clear overlaps (on 1AFO + POPC, 1.2 took the worst
contact from 0.61 Å to 1.997 Å), but it is not a fix for the dilution.
`--membrane-count` does not compensate it: with explicit counts
(packmol-memgen `--lipnum`) the box side is the square root of the sum of
N × APL of its `memgen.parm`, so scaling the counts by F² scales the side by
F and the lipids still go on F times that side. With `--membrane-count
106:27//59:30:30` and 1.2 the side was 87.3 Å, the lipids went in ±52.4 Å and
the water in ±43.6 Å. The diluted start has to relax in the NPT
equilibration; read the plateau check of `analyze`.
Default: packmol-memgen's, 1.0 (the flag is not passed).

The default of `--membrane-nloop` stays packmol-memgen's 20. PACKMOL's own
message says "The default nloop value is 50 for each molecule", but its code
(21.0.1) uses 200 × the number of structure types when no `nloop` is given,
and packmol-memgen always writes one; neither number has been measured on a
bilayer, so molechestra does not pick one.

All the `--membrane-*` options (`-ratio`, `-count`, `-preoriented`, `-dist`,
`-dist-wat`, `-nloop`, `-lip-offset`, `-pbc`) only shape a bilayer: **without
`--membrane` they abort** (exit 2) instead of being ignored and leaving you
with a water box. When resuming a membrane system, `--membrane` comes back from
`state.json`; if that `state.json` predates 2026-12-06, pass `--membrane` and
its `--membrane-ratio` again. If an older run stored one of these options
without `--membrane`, it is only reported as ignored.

A confusing detail: PACKMOL prints `ENDED WITHOUT PERFECT PACKING` **even when
the packing is fine** (it does so with packings molechestra measured as good). That is why molechestra looks at the distances and not at that text. And the
`bilayer.pdb_FORCED` it leaves next to it, with everything forced inside the
restrictions, **is not used and is deleted**: it does not fix the overlaps, it
hides them.

#### Asymmetric bilayers: which leaflet is which

With `//` each leaflet gets its own lipids (`--membrane POPC:CHL1//POPC:POPE:POPS
--membrane-ratio 4:1//2:1:1`). packmol-memgen packs the **first** group in
the **lower** half of the box (negative *z*) and the second in the upper one
(its help: "CHL1:DOPC//DOPE for a lower leaflet with CHL1+DOPC and an upper
leaflet with DOPE"). Which one faces the cytoplasm depends on how the protein
was oriented; molechestra does not call them inner or outer.

After packing (`tleap`) and again in `validate`, molechestra reports the **area
per molecule of each leaflet**: the *xy* area of the box divided by the
molecules of that leaflet (phospholipids by their head phosphorus, sterols by
residue; the protein cross-section is included, so it is an upper bound of
the area per lipid). It also reports the area each leaflet would need with
packmol-memgen's tabulated areas per lipid (column `APL_FF` of its
`memgen.parm`, whose own header says they are "just to have an initial
guess") and the mismatch between the two, |A_up − A_low| / max. It is a
report: it never aborts. For an asymmetric bilayer it also warns that equal
areas do not guarantee zero tension in each leaflet (Doktorova & Weinstein,
*Biophys. J.* 2018,
[doi:10.1016/j.bpj.2018.09.008](https://doi.org/10.1016/j.bpj.2018.09.008)),
and when the tabulated mismatch is above 5 % it says that 5 % is what Park
et al. found tolerable (*J. Chem. Theory Comput.* 2015,
[doi:10.1021/acs.jctc.5b00232](https://doi.org/10.1021/acs.jctc.5b00232)).
The numbers go to `state.json` (`tleap.extra.leaflets`) and to
`validation.json`.

#### The MD protocol of a membrane system

`md-inputs` writes the same stages as for a water box, with these changes
(only for `--membrane`):

| What | Membrane | Source |
|---|---|---|
| Positional restraints | mini1 and mini2 hold the solute **and the lipids**; from mini3 on (heat and every eq stage too) only the solute is held, not the lipids | Amber tutorial 38 (packmol-memgen + Lipid21): minimisations 01/02 hold `:PROTEIN+LIPID`, 03/04 let the membrane move, and the NVT/NPT stages 06/07 restrain only `:PROTEIN`. Holding every lipid atom pins the *xy* area, so the box can only shrink in *z*. **This diverges from Lipid21, Lipid14 and tutorial 16**, which keep the lipids restrained (5-10 kcal/mol/Å²) during their 5 ps NVT + 100 ps NPT heating of pure, already relaxed bilayers; tutorial 38 is the protein + packmol-memgen reference and says "optionally on the membrane" |
| Restraint reference (`-ref`) | every restrained stage (mini2, mini3, heat, each eq stage and each restart stretch) takes as `-ref` the same file as `-c`, i.e. the restart of the stage before; mini1 uses the initial inpcrd for both | Tutorial 38 (equi_input): "-c $OLD -r $NEW.restrt -ref $OLD" in every stage; tutorial 16: "-c 02_Heat.rst ... -ref 02_Heat.rst". The NPT box of a bilayer shrinks a lot in eq1, and a stage that reloads the reference of the original box blew up to NaN (F545). The reference therefore follows the solute from stage to stage instead of staying at the initial pose, so the cumulative displacement of the solute from the initial pose is **not** bounded by the restraints; a stretch of a restarted stage is referenced to the partial restart of the stretch before (`methods` says so, and lists the split stages, whose stretches are in `rep*/eqN.prov`) |
| Heating | 5 ps NVT from 0 to 100 K, then from 100 K to T over the first 100 ps of eq1 (NPT) | Tutorial 38 (06: "Very short (5 ps) NVT heating from 0 to 100K"; 07: 100 → 300 K over 100 ps of NPT); Lipid21 ("Heating to 100 K was performed in a 5 ps NVT simulation", then 100 ps of NPT to the target temperature) |
| Berendsen `taup` | 1.0 ps in eq and production | Amber 26 manual: "The recommended value is between 1.0 and 5.0 ps. Default value is 1.0"; the `prod.in` of Lipid21 uses that default |
| `skinnb` | 5 Å in heat, eq and production | Tutorial 38 (all its MD stages) and tutorial 16 ("Increase skinnb to avoid skinnb errors" while the box changes); Lipid21 uses 3.0 in production, but after 100 ns of equilibration; molechestra's production starts after 5.5 ns (the box may still be relaxing, F567 checks it), so the tutorial value is kept there too |
| Minimisation engine | mini1, mini2 **and** mini3 on the CPU engine (serial `pmemd`, otherwise `sander`); if neither is on the PATH, `run_replicas.sh` aborts (exit 10) instead of minimising on the GPU | Tutorial 38 (equi_input): "all of which I personally run in CPUs, hopefully using the MPI implementation, particularly if the packing is complex; chances of things failing in the minimization step are, from higher to lower likelihood, pmemd.cuda>pmemd.MPI>pmemd>sander". `pmemd.MPI` is not picked automatically (it needs an MPI launcher): give it with `MINI1_ENGINE` |
| Box-change halt in eq | an eq stage that `pmemd.cuda` stops with "Periodic box dimensions have changed too much from their initial values" is continued from its last restart, up to 10 times per stage, each restart with its own `ig` | The message itself: "you will need to restart the calculation from the previous restart file. This will generate new grid cells and allow the calculation to continue. It may be necessary to repeat this restarting multiple times". The 10 is only a robustness cap, with no effect on the protocol: the stage still runs its full number of steps. A halted stretch with NaN or `*****` is a blown-up system and is never restarted (exit 16) |
| Bilayer equilibration | after the restrained eq ramp, one more eq stage (`eq6` with the default ramp): **5 ns of NPT without positional restraints**, with the barostat of production, a frame and a restart every 20 ps. `--membrane-eq-ns NS` changes it, `0` turns it off (with a warning) | Tutorial 38: `08_npt_pbceq.in`, NPT without restraints "to equilibrate PBC dimensions", "completing 5 ns of simulation in NPT" (the file is 2 440 000 × 2 fs; `ntpr = ntwx = 10000`). It is a floor, not a guarantee: the tutorial warns that you "might require longer", LiveCoMS gives 5-10 ns for one-component bilayers and 100+ ns for mixtures, and Lipid21 equilibrated 100 ns. `analyze` checks whether the area reached a plateau (§8). Measured on 1AFO (F546): with 0.5 ns the xy area was still falling −138 to −459 Å²/ns through the production |
| Cutoff | 10 Å in heat, eq and production (9 Å in the minimisations) | Lipid21: "a real space cutoff of 10 Å; a long-range analytical dispersion correction was applied to the energy and pressure". The dispersion correction is `vdwmeth=1`, the engine default, so it is not written |

`--heat-ps` from the console still wins. The ligands, cofactors and site ions
are held exactly as in a water box. Lipids of the BETA extension `lipid_ext`
are not in `lipid21.lib`, so they stay restrained like the solute (the log
says so). A solute residue named like a Lipid21 residue (a ligand called `PC`)
aborts, because the lipids are freed by name.

**Declared differences with the published Lipid21 protocol** (they are
molechestra's closed defaults and are not changed for a membrane): Langevin
`gamma_ln` 2 ps⁻¹ (Lipid21 uses 1); 300 K (Lipid21 simulated each lipid at
its Table 1 temperature, e.g. POPC 303 K, POPE 310 K, POPS 298 K); and the
minimisation (molechestra: 3 stages of 2500 cycles, 2000 steepest descent + 500
conjugate gradient; Lipid21: 10 000 steps, 5000 steepest
descent + 5000 conjugate gradient; tutorial 38: five stages of 10 000).
Lipid21 also equilibrated its bilayers for 100 ns and tutorial 38 notes that
"membranes seem to stabilize their thickness and area per lipid values at
> 50 ns": molechestra's 5 ns of bilayer equilibration is tutorial 38's protocol,
not Lipid21's, so read the plateau check of `analyze` (§8) before quoting an
area per lipid, and lengthen `--membrane-eq-ns` if it says `drift`.

#### Traps

- **MEMEMBED crashes in parallel** (only with `--membrane-orient memembed`).
  With `--cpus 4`, the orientation with
  AmberTools 26's pymemembed died with `BrokenProcessPool`; with a single core
  the same run works. Observed once (2026-11-20). molechestra runs pymemembed with one
  thread anyway: with more, pymemembed re-seeds each of its processes from the
  operating system and the seed is lost.
- **It is slow.** Packing a complete bilayer takes minutes, not seconds, and
  nearly all of it is single-core. Launch it detached.
- `--membrane` needs `packmol-memgen` and `packmol` on the PATH and, with the
  default orientation, PPM3's `immers` (PATH, `$AMBERHOME/bin` or
  `$CONDA_PREFIX/bin`): all ship with AmberTools 26. `molechestra doctor` says so.

---

## 7. Running the dynamics

The standard is **3 replicas × 50 ns**, and both are changed:

```bash
molechestra md-inputs -o systems/X --prod-ns 100 --replicas 5
```

The ns are converted into steps (`nstlim = ns × 1000 / dt`, with dt = 0.002 ps,
or 0.004 with `--hmr`); the replicas propagate to the orchestrator, each with
its own seed `s_r`, from which every stage of the replica takes its own `ig`.

Then:

```bash
molechestra run -o systems/X --systems systems/X --engine pmemd.cuda
```

`--systems` accepts several folders and runs them **in series**, which is the
right thing: a GPU is not shared, and two runs in parallel each go at half
speed.

### The first minimisation runs on CPU

With a GPU engine, `run_replicas.sh` runs **mini1 on CPU** (serial `pmemd`; if
it is not there, `sander`) and everything else on the GPU. The reason:
`pmemd.cuda` in SPFP precision accumulates forces in fixed point, and with
overlapping atoms it overflows and does not bring the energy down (measured: a
system with an overlapping loop ended up with VDW 4.4×10⁶ after mini3 on GPU; on
CPU it went down to 3.7×10⁴). It costs a few minutes on a ~90k-atom system. It
is controlled with `--mini1-engine auto|same|BINARY` when generating the inputs,
or at run time with `MINI1_ENGINE=same bash run_replicas.sh`. It does not
replace `validate`, which stops systems with overlaps earlier (§7.2): it is a
second barrier.

In a **membrane** system (`--membrane`) the whole minimisation (mini1, mini2
and mini3) runs on that CPU engine, as Amber tutorial 38 does, and the script
aborts (exit 10) if there is neither `pmemd` nor `sander` instead of falling
back to the GPU. `MINI1_ENGINE=<binary>` picks the CPU engine for the three
(`MINI1_ENGINE=same` forces the GPU engine, with a warning).

### Restarting an eq stage after a box-change halt (membranes)

`pmemd.cuda` builds its nonbonded grid cells once per run. When the box of an
NPT stage changes too much it stops with "Periodic box dimensions have changed
too much from their initial values", and its own message says to restart from
the last restart file, possibly several times. For a `--membrane` system,
`run_replicas.sh` does that by itself for every eq stage, up to 10 times per
stage (only a robustness cap: it has no effect on the protocol):

- the stage is then made of **stretches**: stretch 1 keeps `rep*/eqN.in`, its
  outputs become `eqN.t01.out/.nc/.engine.log`, and its last restart is kept
  as `eqN.t01.rst.partial` (never `*.rst`, so nothing takes it as a finished
  stage). Stretch *t* runs `eqN.tNN.in` with `nstlim` = the steps left and
  writes `eqN.tNN.out/.nc`; `eqN.rst` appears only when the last stretch ends
  normally at its `nstlim` (final averages and `Final Performance Info`);
- the step a halted stretch reached is the **time of its restart** minus the
  time of the coordinates it started from (`pmemd` does not flush the `.out`:
  Amber 26 manual, `mdout_flush_interval`, 300 s by default, so the `.out` may
  lag). The `.out` is only a lower bound: a restart that is not at a restart
  write (`ntwr`), or behind the last print of the `.out`, or whose time cannot
  be read, stops the script (exit 14) instead of guessing. A restart is never
  deleted;
- if the last energy print of the halted `.out` or its restart has NaN or
  `*****`, the system **blew up** (pmemd.cuda warns that this halt "can also
  occur if the simulation has blown up"): it is not restarted (exit 16);
- every stretch has its own `ig` (`ig = s_r + 50000 + 1000·(t−1) + n` for
  stretch *t* of eq stage *n*, raised while it collides), from a table written
  into the script and recorded in `state.json` (`restart_seeds`);
- a `&wt` window (the 100 K → T ramp of eq1) is shifted so it continues from
  where the halted stretch left it;
- `rep*/eqN.prov` lists the stretches (`stretch t ig=... start_step=...
  steps=... status=...`) and the log says which stretches make up the stage;
- after 10 restarts of the same stage the script stops (exit 15): the box is
  still far from its equilibrium density and the packing needs a look.

Any other failure is not retried. Production chunks are not restarted
automatically (with `--chunk-ns`, relaunching the script reruns the failed
chunk from its start).

### Write frequencies

In `md.in`, all four default to 1000 (one record every 2 ps):

| Flag | What it controls |
|------|------------------|
| `--ntpr` | energies printed to the `.out` |
| `--ntwr` | restart frequency |
| `--ntwx` | **trajectory frames — this is what decides how much disk you use** |
| `--ntwe` | energies written to the energy file |

With `ntwx=1000`, 50 ns give 25,000 frames per replica: on a ~60,000-atom
system that is about 18 GB per replica. Halving it to 500 doubles both.

### Equilibration is stepwise

Equilibration is **5 stages of 100 ps** that progressively release the
restraints, `5 → 2 → 1 → 0.5 → 0` kcal/mol, and the last one runs **without
restraints** (500 ps in total).

The reason: going from 1 kcal/mol to 0 in one jump at the start of production
gives the solute a kick in precisely the first frame you measure. The final free
stage also lets the volume and the density settle **before** you start counting.

| Option | Default | What it does |
|--------|---------|--------------|
| `--eq-stages` | `5,2,1,0.5,0` | Restraint weights of each stage, in order |
| `--eq-ps` | `500` | **Total** equilibration length, split across the stages |
| `--heat-ps` | `100` | Heating length |
| `--membrane-eq-ns` | `5` | Only with `--membrane`: ns of NPT without restraints after the stages above (§6.6); `0` turns it off |

`--eq-stages 1` gives a single 500 ps stage at 1 kcal/mol (the original
protocol).

### Thermostat and barostat

The default is **Langevin** with a **Monte Carlo** barostat. The **Berendsen**
thermostat (`ntt=1`) is kept only to reproduce old runs: it does not sample the
canonical ensemble — it suppresses kinetic energy fluctuations and produces the
*flying ice cube* artefact — and the published recommendation is not to use it
except to replicate previous work.

| Option | Default | What it does |
|--------|---------|--------------|
| `--thermostat` | `langevin` | `langevin` (`ntt=3`) or `berendsen` (`ntt=1`, only to reproduce old runs) |
| `--gamma-ln` | `2.0` | Langevin collision frequency (ps⁻¹) |
| `--barostat` | `mc` | `mc` (Monte Carlo, `barostat=2`) or `berendsen` |
| `--temp` | `300` | Production temperature (K) |
| `--dt` | `0.002` | Integration step (ps). With `--hmr` it becomes `0.004` on its own |

With Langevin there is a stochastic term, so the `ig` seed **does matter**.
Heat, every equilibration stage and every production chunk is a new engine call
from the restart of the one before, and the restart does not carry the state of
the generator (see "Every chunk gets its own seed" below), so each one gets its
own `ig`:

    heat:                     ig = s_r
    equilibration stage n:    ig = s_r + 50000 + n

`s_r` is the seed of the replica (`--seeds`, default 11111, 22222, 33333, …).
The offset 50000 is half the segment stride of `continue` (100000): it keeps
the equilibration stages away from the production chunks (`s_r + k`) and from
the later segments; it is an index, not a physical parameter. A value already
taken is raised by 1 until it is free. The table is written into
`run_replicas.sh` (`EQ_SEEDS`) and into `state.json` (`equil_seeds`,
`{"rep1": {"heat": …, "eq1": …}}`), and the effective input of each stage,
`rep*/<stage>.in`, is written only when that stage runs, so it always says the
`ig` it ran with. Stages that already ran under finished production chunks
(a run started with an older orchestrator, where every stage used `s_r`) keep
the `ig` they ran with when you regenerate `md-inputs` in that work dir: they
are never redone there, and the record says what ran (`equil_seeds_kept`;
`methods` says how many). Those kept values belong to the `rep*/` of that work
dir only: when `run_replicas.sh` runs several system folders (`run --systems A
B`), every other folder takes the table of the rule (`EQ_SEEDS_FRESH` in the
script, `equil_seeds_fresh` in `state.json` when it differs, and likewise
`chunk_seeds_fresh` for production), and the log says so. The orchestrator substitutes all of it on its own. That is why the `.in`
files in the root directory carry `ig=IG_PLACEHOLDER` and are **not run by
hand**: the entry point is `run_replicas.sh`.

To repeat an old run exactly:

```bash
molechestra all ... --thermostat berendsen --barostat berendsen --eq-stages 1 \
               --ff-ligand gaff --charge-model bcc
```

### Doubling the sampling: `--hmr`

`--hmr` (in the `tleap` stage) moves mass from heavy atoms to their hydrogens
until they reach 3.024 amu. The total mass does not change, the fastest X–H
vibrations disappear and the system tolerates `dt = 4 fs` instead of 2.

```bash
molechestra all ... --hmr        # md-inputs sets dt=0.004 and half the steps by itself
```

**Measured on a 91,290-atom system (an RTX 5080 workstation): 121.96 → 200.63
ns/day, 1.64×.** The unrepartitioned `prmtop` is kept as
`<SYS>.prmtop.pre-hmr`, and `validate` checks that the topology you are about to
run really is repartitioned (running `dt=4 fs` on an unrepartitioned one blows
it up).

### Your own restraints: `--restraint`

Besides the positional restraints of the protocol you can ask for your own
**distance, angle and torsion** restraints: hold a catalytic distance while the
solvent equilibrates, keep a torsion in a window, keep the ligand from drifting
off in the first nanoseconds. They are written as Amber NMR-style restraints
(`nmropt=1` plus a `DISANG=restraints.disang` file with one `&rst` per
restraint).

```bash
molechestra md-inputs -o systems/X \
  --restraint "dist :145@OG :LIG@C7 r1=0 r2=2.8 r3=3.5 r4=6 k=10" \
  --restraint "torsion :LIG@C1 :LIG@C2 :LIG@C3 :LIG@N1 r1=120 r2=170 r3=190 r4=240 k=5" \
  --restraint-stages heat,eq
```

Each restraint is `TYPE MASK... r1= r2= r3= r4= rk2= rk3=` (or `k=` for
`rk2 = rk3`):

| Part | Meaning |
|------|---------|
| `dist` / `angle` / `torsion` | 2 / 3 / 4 positions |
| mask | **one atom**: `:RESNUM@ATOM`, `:RESNAME@ATOM` (a name that only one residue has, e.g. `:LIG`) or `@ATOMNUM` |
| `com(MASK)` | the **centre of mass** of everything `MASK` selects, e.g. `com(:12-20@CA)` |
| `r1 ≤ r2 ≤ r3 ≤ r4` | Å for distances, **degrees** for angles and torsions |
| `rk2`, `rk3` | kcal/(mol Å²) for distances, kcal/(mol rad²) for angles and torsions |

The energy is a flat-bottomed well: zero between `r2` and `r3`, `rk2 (r − r2)²`
from `r1` to `r2`, `rk3 (r − r3)²` from `r3` to `r4`, and linear beyond `r1` and
`r4`. **Amber puts no 1/2 factor in front**: `k = 10` here is the same well as
`k = 20` in an engine that writes `(k/2) x²` (OpenMM, GROMACS).

Two rules follow from how Amber evaluates the well, and md-inputs enforces them:
a wall needs width (`r3 = r4` leaves **no** upper wall at all, whatever `rk3`
is, because the tail beyond `r4` has the slope of the parabola at `r4`; the same
for `r1 = r2` below, except a lower side pinned at 0), and for a **torsion**
`r1` and `r4` must lie within 180° of the window centre `(r2 + r3)/2` (Amber
takes the angle to ±180° of that centre, so a wall further away is never
reached). Windows that cross ±180° are fine (`r1=100 r2=170 r3=190 r4=260`).
Use a decimal point (`k=1.5`, not `1,5`).

There are **no default numbers**: all six values (or four plus `k`) are
required, and so is `--restraint-stages` (a comma list of `min`, `heat`, `eq`,
`prod`, or `all`), because restraining production changes the ensemble you
sample and that has to be your decision. Several restraints can go in a file
with `--restraints-file restraints.json` (or `.yaml`):

```json
[{"type": "dist", "atoms": [":145@OG", ":LIG@C7"],
  "r1": 0, "r2": 2.8, "r3": 3.5, "r4": 6, "rk2": 10, "rk3": 10,
  "label": "nucleophilic attack"}]
```

**The residue number is the prmtop's**, which tleap numbers from 1 in the order
of the system, not the PDB numbering. Each mask is resolved against the real
`SYS.prmtop` and has to select **exactly one atom**: if the residue does not
exist, if `:ALA@CB` matches several residues, or if the atom is not in the
residue, md-inputs stops and lists what is there (a position may also be a
group of atoms, see below). The log and `state.json` record each restraint
with its atom numbers and names (`SER 145 OG (atom 2214)`) and its value in the
starting structure, and `molechestra methods` describes them. If a restraint starts
outside its window in `min`/`heat`/`eq`, md-inputs warns: the positional
restraints of those stages hold the solute near the starting structure and pull
against yours, so check the `NMR restraints` energy in the `.out` files.

#### A group of atoms: `com(MASK)`

A position can be the **centre of mass** of a group instead of a single atom:
the distance between two domains, between a ligand and the centre of a pocket,
between a ring and a residue. You have to ask for it explicitly, by wrapping a
mask in `com(...)`, so that a range written by mistake never turns into a
restraint you did not mean:

```bash
molechestra md-inputs -o systems/X \
  --restraint "dist com(:120-135@CA) com(:LIG) r1=0 r2=4 r3=6 r4=12 k=5" \
  --restraint-stages eq
```

Inside `com(...)`, **with no spaces**, goes `:RES[,RES...]` and/or
`@ATOM[,ATOM...]`: `com(:LIG)` (every atom of the ligand), `com(:12-20@CA)`
(the CA of a loop), `com(:145,146,150)`, `com(@2310-2325)`. Residue numbers are
the prmtop's, as always. Wildcards, distance selections and the rest of the
cpptraj mask grammar are **not** accepted, and an atom name that is not in the
chosen residues stops the run: molechestra resolves the masks itself and will not
guess. Groups work for the three types, and can be mixed with single atoms
(`angle com(:1-20@CA) :145@OG :LIG@C7`). A residue **name** that several
residues share puts all of them in the group: `com(:LIG)` with two copies of
the ligand is the centre of mass of **both**. That is legitimate for a group
(for a single atom it is an error), and md-inputs says so in the log.

Amber writes a group as a **negative `iat`** plus the atom list in `igrn=`
(Amber 26 Reference Manual, §31.1, pp. 676-677). Four consequences you may
want to know about:

- the position used is the **centre of mass** (`ir6=0`, which md-inputs writes
  in every `&rst` that has a group, because that setting is inherited from the
  previous namelist of the same file if it is left out). The starting value
  md-inputs reports is measured the same way, mass-weighted;
- **at most 200 atoms per group**. That is sander's limit, and `mini1` can run
  with sander (`--mini1-engine auto`), so it is the one that counts; a bigger
  mask stops with the explanation. The CA of a region are usually a better
  group than all of its atoms anyway;
- a centre is not an atom. A group 10 Å wide whose centre is held at 4 Å from
  another one does **not** mean any two atoms are 4 Å apart; md-inputs warns
  when the group reaches further from its own centre than the window you asked
  for, and when the group spans more than one molecule of the topology (a
  centre of mass of two molecules that drift apart means nothing);
- the manual **does not say** whether `pmemd.cuda` supports group restraints
  (its GPU chapter only rules out `nmropt > 1`), and the sentence that extends
  groups to **angles and torsions** lists them beside two restraint types the
  same section marks "sander only", so pmemd is not covered there either. A
  group in a *distance* is the manual's own worked example. molechestra has not
  verified either case on a run and warns about both: before a long run,
  compare the `NMR restraints` energy of step 0 against a few steps of the
  same system in sander.

Compatibility:

- **Membranes** (`ntp=3`): compatible, nothing changes.
- **HMR**: the `.disang` does not change, but the centre of mass of a group
  is computed with the **repartitioned** masses (`--hmr` replaces the canonical
  prmtop), so it does not sit where it sits with real masses. Measured on the
  test peptide: a whole residue moves 0.009-0.073 Å, the CA of the chain
  0.101 Å and a methyl group 0.146 Å. molechestra and the engine agree with each
  other (both use the prmtop that runs); what shifts is the number you may have
  measured in cpptraj or VMD to pick `r2`/`r3`.
- **Production** (`prod`): `md.in` is written with `iwrap=0`. `&rst` distances
  are not imaged and `iwrap=1` wraps the restart; the next chunk would start
  with the two atoms possibly in different periodic images. `analyze`
  re-images anyway.
- **GaMD** with restraints in production: refused (whether the restraint
  energy enters the boosted potential has not been verified). Restraints in
  `min`/`heat`/`eq` are fine with `--gamd`.
- **`export`** to OpenMM/GROMACS: refused while the system has restraints;
  exporting without them would run a different protocol.

`run_replicas.sh` copies `restraints.disang` into each system folder, because
the `.in` files name it with a relative path. Its atom numbers belong to **one**
topology: the script checks the sha256 of each folder's prmtop and stops if it
is not the one md-inputs resolved the masks against (with `run --systems A B`,
generate the inputs for each system separately).

---

### Running in a queue with a time limit

The usual problem: the queue gives you 24 h, the MD needs 40. The solution is to
split production into chunks and let the job resume.

```bash
molechestra md-inputs -o systems/X --chunk-ns 10 --slurm \
    --slurm-partition gpu --slurm-time 24:00:00 --slurm-chain 4
sbatch submit.slurm
```

That leaves production in 10 ns chunks (`rep*/md.001.nc`, `md.002.nc`, …) and a
`submit.slurm` that queues four chained jobs. Each one **skips what is already
done**, so:

- if the walltime cuts the job, the next one carries on where it was;
- if the node dies, you resubmit and lose no more than the chunk in progress;
- once everything is done, the leftover links finish in seconds.

Three things molechestra does so that this does not bite you:

- **Each chunk's `.rst` is renamed only once pmemd finishes cleanly.** A chunk
  cut in half leaves a `.tmp`, which does not count as done, and is redone in
  full. If it counted, the trajectory would have a hole and you would not know.
- **`--chunk-ns` switches off the orchestrator's automatic cleaning.** If it
  kept deleting `rep*/` at startup, every link of the chain would start from
  scratch and the job would never finish. To start from scratch on purpose,
  delete `rep*/` by hand.
- **Minimisation, heating and equilibration are reused only if they match the
  current inputs.** Next to `mini3.rst` and each `heat.rst`/`eq*.rst` the
  orchestrator writes a `.prov` file with the sha256 of what that stage was run
  from: prmtop, inpcrd, its `.in` (with that stage's `ig`), its input
  coordinates and, if the `.in` reads it, the restraints file. If any of them
  changed (a re-parameterised
  system, `md-inputs --regen-inputs` with another `--temp` or other
  restraints), that stage and the ones after it are redone, and the log says
  why. It compares contents, not dates, so copying the folder with `cp -a` or
  working on an NTFS disk does not trigger redos. If production chunks were
  already run from an equilibration that no longer matches, it **stops** (exit
  13) instead of mixing two provenances: restore the old inputs, or move
  `rep*/md.*` away to restart production from a new equilibration. A folder
  run by an orchestrator older than this check has no `.prov` files; if you
  know they match the current inputs, `ADOPT_PROVENANCE=1 bash run_replicas.sh
  ...` writes them from the current inputs (with a warning) and resumes. It
  never overrides a record that does not match, and never adopts a stage that
  comes after one it has just redone. It also refuses (exit 13) when the
  effective input of the stage, `rep*/<stage>.in`, says it ran with another
  `ig` than the one the script gives it: that happens if `md-inputs` was
  regenerated where it cannot see `rep*/`; regenerate it in the work dir that
  holds them, so the stages under the chunks keep the `ig` they ran with.

The chain's `sbatch` goes **at the beginning** of the script, not at the end: if
the walltime kills it, an `sbatch` placed at the end would never get to run.

Check the `#SBATCH` headers before submitting: partition, account and GPU
resource change from cluster to cluster.

### Running the MD in batches: `molechestra continue`

100 ns, look at them, 100 ns more. The MD is run in batches and you decide, with
the first half in front of you, whether the second one is worth it.

```bash
# first batch
molechestra md-inputs -o systems/X --prod-ns 100 --chunk-ns 10
bash systems/X/run_replicas.sh systems/X
molechestra analyze -o systems/X

# 100 ns more on each replica
molechestra continue -o systems/X --add-ns 100
bash systems/X/continue_001/continue.sh
molechestra analyze -o systems/X --force
```

`continue` **writes** the next segment and does not run anything, the same
division of labour as `md-inputs` and `run`. It leaves
`systems/X/continue_001/` with:

| file | what it is |
|---|---|
| `md.in` | production input of the segment: the same one as the batch being continued, with the chunk's `nstlim` |
| `continue.sh` | runs only production, chaining the chunks; every path inside it is relative, so the folder can be copied to another machine |
| `CONTINUE.json` | where it came from: the `.rst` of each replica with its sha256, the prmtop with its sha256, how many ns there were (measured, see below), how many are added, the seed of each replica and the `ig` of each chunk (`chunk_seeds`) |

How many ns each replica already had is **measured**, not computed from the
chunk length: for each production piece, the time in its restart minus the time
its `.out` says it began at, all added up. If a `.out` is missing, that number
is recorded as `null` and `continue` warns you. It is recorded per replica
(`ns_before_by_replica`, `ns_total_by_replica` in `CONTINUE.json`); the single
`ns_before` is filled only when every replica has the same measured value, and
`molechestra methods` says "not measured" or gives the range across replicas
instead of one number that is false for some. The chunk length of a new
segment is the one **in use**: the one of the last segment if there was one
(a segment written with `--chunk-ns` changes it), otherwise the one of `md.in`.

The new chunks carry on the numbering **in the same `rep*/`** (`md.011.nc`,
`md.012.nc`, …), which is what makes `analyze` read the two batches as one
trajectory: it loads every `rep*/md.*.nc` of a replica, in order, with several
`trajin`. You do not have to do anything for that.

#### Starting from a prmtop and a `.rst` from anywhere

If the restart comes from another run, another folder or another machine, pass
the two files and a destination:

```bash
molechestra continue --prmtop /data/sysA.prmtop --rst /data/rep1/md.010.rst \
                --add-ns 100 --chunk-ns 10 -o segment2
bash segment2/continue_001/continue.sh
```

One `--rst` per replica (`--rst a.rst b.rst c.rst` gives `rep1/`, `rep2/`,
`rep3/`). The topology and the restarts are **copied into `-o`**, so the segment
is self-contained and still readable in six months: `continue.sh` runs with the
copy, so the paths you typed may be relative to wherever you were. `molechestra
analyze -o segment2` measures **this segment only**: the trajectory of the
previous batch is not there.

`-o` has to be a folder **with no production and no earlier segment** in it.
A segment by path numbers its chunks from `md.001` and its script skips every
chunk whose `.rst` already exists, so pointed at a folder that already ran it
would run nothing and still record the ns. `continue` aborts if `-o` holds a
`rep*/md.rst` or `rep*/md.NNN.rst`, a previous segment, a prmtop with the same
name and another content, or a `rep*/start.rst` that is not the restart you
passed. A segment by path is not extended in place: to go on from it, continue
by path again from its last `rep*/md.NNN.rst` into **another** folder, and pass
the folders to `--traj` in order.

To analyse both together, pass them with `--traj`, **the old batch first**:

```bash
cd segment2      # a relative --traj is taken relative to -o
molechestra analyze -o . --traj /data/rep1/md.*.nc rep1/md.*.nc
```

The segment numbers its chunks from `md.001.nc` again, so the number alone
cannot say which batch comes first. Folders with the same name (`rep1`) are
joined into one replica; inside each folder the chunks are sorted by number,
and the folders keep **the order you gave them**, which is the time axis.
`analyze` logs that order, and it aborts if the segment's `CONTINUE.json`
contradicts it: the segment passed before the batch it continues, or a
segment `rep1` that was started from the old `rep2` (the first `--rst` you
gave) being glued to the old `rep1`, or a segment started from `md.004.rst`
with the old `md.005.nc` and `md.006.nc` also given (they are another branch:
pass the old batch only up to the chunk the segment started from).

If the system is a **bilayer**, pass `--membrane` here as well (e.g.
`--membrane POPC`): it sets the ensemble that `md-inputs --membrane` writes,
the semi-isotropic barostat (`ntp=3`) with Berendsen. `continue` recognises
the Lipid21 residues in the prmtop and aborts if they are there and
`--membrane` is not: with `ntp=1` the box scales equally along the three axes
and the bilayer deforms. A Lipid21 phospholipid is a head plus its tails
(POPC = `PC` + `PA` + `OL`), so a single Lipid21 code alone (`PC` is also
phosphocholine) only gives a warning. Only the Lipid21 residue names are
recognised: a bilayer whose prmtop names its lipids otherwise (e.g. `POPC`
from CHARMM) is not detected, and you have to pass `--membrane` yourself.

#### What it checks before writing anything

A restart that does not belong to the topology does not make pmemd complain: it
runs and gives you numbers. `continue` aborts on each of these:

- **a truncated `.rst`**, meaning a write cut off halfway (a full disk, a node
  that died while writing). It is caught by counting: an ASCII restart carries
  3N, 3N+6, 6N or 6N+6 numbers and nothing else, and a NetCDF one declares in
  its header where its data ends.
- **a run that did not finish.** Counting does not catch this one. pmemd
  rewrites the *whole* restart every `ntwr` steps, so a run killed between two
  writes (walltime) leaves a complete restart of an intermediate step. In your
  own work dir each production piece (`md.rst`, `md.NNN.rst`) is checked
  against its `.out`: the run finished only if the `.out` has its final
  averages at `NSTEP = nstlim` and `Final Performance Info`, and the time in the
  restart is the time the `.out` finished at. If a piece did not finish,
  `continue` aborts. Run it again, or continue from that point by path into
  another folder. With `--rst`, the `.out` with the same name next to it
  (`md.010.rst` → `md.010.out`) is read if it is there: a run that did not
  finish is reported and recorded in `CONTINUE.json` (`source_run`), but not
  refused, because that segment makes no claim about the ns before it.
- **a `.rst` with no velocities.** `irest=1` continues from the velocities of
  the file and a minimisation restart (`mini3.rst`) does not carry them, even
  though it looks almost the same. Velocities that are all zero are the same
  thing written down differently.
- **another system with the same number of atoms.** `NATOM` does not identify a
  topology. What does is the geometry of the bonds with hydrogen: with `ntc=2`
  SHAKE holds them at their `BOND_EQUIL_VALUE`, so in the restart of *this*
  topology the deviation is ~0, and in one of another system it is of the order
  of the bond. Two measurements, not one: the median over all of them, and any
  single bond more than 20 % off, which is what catches a system where only a
  part was swapped (in a solvated box ~90 % of those bonds are water, and the
  water lines up even when the solute does not). It also catches a run that
  blew up. It only sees what moves the bonds with hydrogen, so it does **not**
  catch: a residue or a ligand moved as a whole; another ligand with the same
  number of atoms, unless its atoms come in a different order; two enantiomers
  of the same ligand written with the same atom order (a molecule and its
  mirror image have the same bond lengths); or two topologies with the same
  connectivity and different parameters (other charges, another force field).
  For that last case, in your own work dir the sha256 of the prmtop is compared
  with the one the previous segment recorded, and `continue` aborts if it
  changed (a prmtop regenerated with tleap counts as changed too). With
  `--prmtop` + `--rst` it is only recorded.
- **a prmtop with a box and a restart without one, or the other way round.**
  Careful with `strip.prmtop`: stripping keeps the box of the original, so a
  topology with a box is no proof that it is the one that ran.

And the time step is **measured** on the prmtop you hand over, not remembered
from a flag: `--hmr` replaces the topology with one that has the same number of
atoms and `dt = 4 fs` instead of 2.

Two more things it will not do quietly. The segment runs with the **`md.in` of
the batch it continues**, so `--thermostat`, `--barostat`, `--temp`, `--ntwx`,
`--replicas` and the rest are not applied here and it says so: changing them
halfway would make the two halves different simulations. And it **refuses a
GaMD work dir**: `gamd.in` is written with `irest_gamd=0`, which means the
boost parameters are computed in the run that writes them, so carrying on with
a plain `md.in` would make `analyze --gamd` reweight two different boosts as if
they were one.

#### Every chunk gets its own seed

An Amber restart carries coordinates, velocities, box and time, and **not** the
state of the pseudo-random generator, and every chunk is a new engine call from
a restart. A chunk run with the same `ig` as the previous one replays the same
sequence of Langevin random forces. Sindhikara *et al.* (2009) *J. Chem. Theory
Comput.* **5**, 1624 (doi 10.1021/ct800573m) measured the trajectory
synchronisation that reusing a seed produces, and their abstract names
"sequential restart simulations" among the situations where it happens.

So every production chunk, in the first batch (`--chunk-ns`) and in every
segment of `continue`, runs with its own `ig`:

    ig(replica r, chunk k) = s_r + k

where `k` is the global chunk number (the `NNN` of `md.NNN.nc`, 1 for a single
`md.nc`) and `s_r` is the seed of the replica in that batch: in the first batch,
the replica seed, which heat uses (production avoids it and every `ig` of the
equilibration stages); in a segment, the segment seed: the base seed + 100000 × segment, or,
with `--seeds`, the value you give, used as it is (no shift). If a value is
already taken by this system, it is raised by 1 until it is free. The
table is computed once and written into the script, so relaunching it gives a
chunk the same `ig` again; each chunk runs from its own input,
`rep*/md.NNN.in` (`rep*/md.in` for a single chunk). The rule and every
effective `ig` are written down in `state.json` (`chunk_seeds`), in
`CONTINUE.json` and in the text that `molechestra methods` generates, which says the
production was run in batches instead of hiding it in a single total.

- Chunks already finished by a script older than this rule ran with the seed of
  their replica: regenerating `md-inputs` over them records exactly that (and
  warns), and `methods` says how many.
- `--seeds` only takes positive integers: `ig=-1` is Amber's seed from the
  clock, which cannot be reproduced, and the rule `s_r + k` would turn it into
  fixed seeds nobody asked for. (What the engine does with other negative
  values is not relied on.)
- A `continue --rst` into a **new** work dir starts again at chunk 1 with no
  history to compare against: two such continuations with the same base seeds
  get the same `ig`. Pass `--seeds` there.

#### Adding ns to a chunked run, by hand

The other way round still works: raising `--prod-ns` and regenerating the inputs
adds chunks, as long as **the length of a chunk does not change**.

```bash
molechestra md-inputs -o systems/X --prod-ns 200 --chunk-ns 10   # was 100
bash systems/X/run_replicas.sh systems/X                    # chunks 1-10 skipped
```

It works when `--chunk-ns` divides `--prod-ns`. When it does not, the chunks are
made all equal (`prod / ceil(prod/chunk)`), so changing `--prod-ns` changes the
length of a chunk: the ones already finished are skipped with their old length,
the new ones run with another, and the total would not be the one on the label.
If you ask for that over a production with finished chunks, `md-inputs` aborts
and points you at `continue`, which keeps the chunk that is in use.

### The MD does not fit on the disk

One 50 ns replica of a 60,000-atom system takes ~18 GB, and 88 % of that is
water you are going to throw away anyway. `--ntwprt auto` saves **only the
solute** in the production trajectory:

```bash
molechestra md-inputs -o systems/X --ntwprt auto
```

Measured: in 3ZDN that is **7483 out of 60,903 atoms (12 %)** and in 5G6R 8795
out of 87,337. The trajectory comes out 8–10 times smaller. The restart files
still carry the complete system, so resuming and continuing work the same.

`analyze` works out on its own that the trajectory is truncated (it reads the
atom count from the `.nc` header), uses the solvent-free topology and skips the
stripping step, which was the most expensive one anyway. The box is still
written in the `.nc`, so `autoimage` works the same. Crystal ions that come
before the solvent (the Zn²⁺ of a carbonic anhydrase, the Ca²⁺ of calmodulin)
are solute for both: they stay in the trajectory and in the stripped topology.
If a `strip.prmtop` saved from a previous run does not have the right atoms,
`analyze` says so and redoes it on its own.

**What you lose**: the waters. If you are going to look at hydrogen bonds with
the solvent or at site waters, run with `--ntwprt off` (the default). And if you
kept crystallographic waters with `--keep-waters`, careful: they are `WAT`
residues and the automatic truncation leaves them out; in that case pass the
number by hand with `--ntwprt N`.

### Running the same protocol in OpenMM or GROMACS

```bash
molechestra export -o systems/X --format openmm     # -> systems/X/openmm/
molechestra export -o systems/X --format gromacs    # -> systems/X/gromacs/
```

This reproduces the **protocol**, not the run: between different engines the
trajectories diverge from the first step. The parameters come from what
`md-inputs` actually used (from `state.json`), not from the defaults.

**OpenMM** needs no conversion: it reads `prmtop`/`inpcrd` directly. A
`run_md.py` is written with the whole protocol — minimisation in three steps,
NVT heating with a 100→T ramp, the barostat switched on only afterwards,
stepwise equilibration and production — and the two files are copied next to it
so that the folder is self-contained.

```bash
cd systems/X/openmm && python run_md.py --rep 1
```

**GROMACS** does get converted, with ParmEd. You get `topol.top`, `conf.gro`,
the `.mdp` files for each stage, the restraints and a `run_gromacs.sh`. The
restraint `#include` lines are **already placed** in their `moleculetype`: the
`topol.top` of a solvated system has ~83,000 lines and editing it by hand is
where things break.

Each folder carries a `README.md` that says, line by line, what is equivalent and
what is an approximation. The three that matter:

| AMBER | GROMACS | |
|---|---|---|
| Monte Carlo barostat | `pcoupl = C-rescale` | **approximation**: not the same algorithm, but the only one in GROMACS that samples the correct NPT |
| dispersion correction (implicit) | `DispCorr = EnerPres` | **essential**: without this the density does not match |
| `gamma_ln = 2.0` (ps⁻¹) | `tau-t = 0.5` (ps) | it is the **inverse**; copying the 2.0 would give 4× the friction |
| plain cut-off | `vdw-modifier = none`, `coulomb-modifier = none` | GROMACS shifts the potentials by default: it does not change the forces, but the potential energy is not comparable with AMBER's |

`run_gromacs.sh` calls `gmx grompp` **without `-maxwarn`**: if grompp warns
about something, the run stops and the warning gets read. The restrained NPT
stages carry `refcoord-scaling = all`: pressure coupling with absolute position
restraints is a grompp warning without it. pmemd also scales the restraint
references with the box, by the centre of mass of each molecule; GROMACS has no
per-molecule option, and `all` (every reference coordinate scaled) is the
approximation. `com` uses one centre of mass for every restrained molecule, and
on a bilayer it made the equilibration blow up.

**Membrane systems** (`--membrane`) are exported with the **semi-isotropic**
ensemble AMBER runs them in (`ntp=3, csurften=3, gamma_ten=0.0`: x and y
coupled, z free, zero surface tension). The export knows the system is a bilayer
from `state.json` (what `tleap` and `md-inputs` recorded); only if `state.json`
says nothing does it look for Lipid21 residues in the prmtop, and it logs it.

| AMBER (bilayer) | OpenMM | GROMACS |
|---|---|---|
| `ntp=3, csurften=3, gamma_ten=0.0`, Berendsen | `MonteCarloMembraneBarostat`, `XYIsotropic` + `ZFree`, tension 0 | `pcoupl = C-rescale`, `pcoupltype = semiisotropic`, `ref-p = 1.0 1.0`, `compressibility = 4.5e-5 4.5e-5` |

The ensemble is the same; the **algorithm is an approximation** in both engines.
AMBER uses Berendsen because the Lipid21 paper measured that, in AMBER, the Monte
Carlo barostat depresses the area per lipid (by 3.78 Å² on average). OpenMM only
ships Monte Carlo barostats, and whether its membrane barostat shows the same
bias has not been measured: compare the area per lipid with the AMBER run before
trusting it. GROMACS' C-rescale is Berendsen's exponential relaxation plus a
stochastic term that gives the correct volume fluctuations (GROMACS' own
Berendsen "does not yield a correct thermodynamic ensemble"). Its `tau-p` is
the Berendsen `taup` that `md-inputs` writes for a bilayer (1.0 ps). If
`md-inputs` has not been run, or recorded `ntp=1` for a bilayer, the README says
so instead of claiming an AMBER protocol that did not run.

The rest of the membrane protocol of `md-inputs` is exported too, read from the
same constants (never copied):

| AMBER (bilayer) | OpenMM | GROMACS |
|---|---|---|
| `cut=10.0` in heat, eq and md (Lipid21); `cut=9.0` in the minimisations | 0.9 nm for the minimisations, then `setCutoffDistance(1.0 nm)` and `reinitialize(preserveState=True)` | `rvdw = rcoulomb = 0.9` in `min_*.mdp`, `1.0` in the rest |
| heat: 5 ps NVT, 0 → 100 K over the whole stage, starting from rest | velocities set to zero and a stepwise ramp of the integrator temperature | `annealing = single`, `annealing-temp = 0 100`, `gen-vel = no` |
| eq1: 100 K → T over the first 100 ps, under NPT | the same stepwise ramp, moving the barostat temperature with it | `annealing-time = 0 100`, `annealing-temp = 100 T` in `eq1.mdp` |
| lipids restrained only in mini1/mini2 | a second restraint force (`k_lip`), switched off after the minimisations | `POSRES_LIP_<w>` includes, switched on only by `min_25.mdp` and `min_15.mdp` |
| `skinnb=5` in the MD stages | nothing to set: OpenMM has no pair-list buffer parameter | nothing to set: `verlet-buffer-tolerance` sizes the buffer |

`skinnb` is pmemd's pair-list buffer and does not change the model. The
temperature ramps of the OpenMM script go in 20 steps; AMBER and GROMACS move
the target every step. The lipid restraint goes per atom, by residue name, as
AMBER's `restraintmask`: a residue outside `lipid21.lib` (a `lipid_ext` head)
stays held like the solute. If `md-inputs` ran on the bilayer without
`--membrane`, or before this protocol existed (cut 9 Å, generic heating), the
export **stops**: regenerate the AMBER inputs with `molechestra md-inputs --membrane
...` and export again, so both engines run the same protocol.

---

### 7.1 When fpocket misses the catalytic site

In proteins with a cofactor, fpocket's ranking may put first a pocket that is
not the active site (this happens in apo 5G6R). If you already know which the
catalytic residues are — by homology, or by aligning with a holo structure —
you can centre the box on them:

```bash
molechestra all ... --center-on residues --center-residues 'A:187,A:241'
```

It accepts ranges and several chains: `'A:187,A:120-122,B:45'`. The chain is
optional. The centre is the centroid of the **heavy atoms** of those residues,
and the box is computed with the same rule as fpocket (extent plus
`--pocket-pad`, clamped to [20, 30] Å) unless you pass `--box`.

If one of the residues you asked for does not exist in the structure, it
**aborts**: a mistyped number would move the box without you noticing.

---

### 7.2 What molechestra checks before you waste GPU time

Two checks that avoid runs thrown in the bin:

- **Steric clashes** (`assemble`): if the ligand or the cofactor ends up
  overlapping the rest of the system — heavy atoms closer than 2.0 Å — the
  stage aborts and tells you which pairs. A pose buried inside the protein goes
  through `tleap` without complaint and is only noticed when the minimisation
  blows up or, worse, when the ligand settles deformed. Between 2.0 and 2.4 Å
  it warns without aborting. `--allow-clashes` is still there, if you know the
  contact is legitimate.
- **Periodic image** (`validate`): it measures the minimum separation between
  the solute and its periodic copy on the starting coordinates of the MD (the
  inpcrd; in a bilayer the lipids are not solute) and warns if it falls below
  the cut-off the MD runs with (9 Å; 10 Å for a membrane). The warning names
  `--buffer`, or `--membrane-dist`/`--membrane-dims` for a membrane. The
  number goes into `validation.json` and `methods` states it, with its
  cut-off. A `validation.json` written before this measurement (ANALISIS
  F672) measured the solute before tleap rotated it; `methods` does not state
  that one and says so in the log: run `validate` again.

---

### 7.3 Crystallographic waters and crystal ions

By default molechestra discards the crystal waters (tleap solvates again) and
**stops** at a metal, so that it is not lost silently. Both can be kept.

#### Active-site waters

```bash
molechestra all ... --keep-waters site           # the ones within 5 Å of the site
molechestra all ... --keep-waters site --water-radius 8
molechestra all ... --keep-waters all            # every crystal water
```

Bridging waters in the active site often have a structural or functional role.
Careful: **by default the docking receptor does not see them**, so the ligand
may dock on top of one; `assemble` discards any water left within 2.2 Å of a
heavy atom of the ligand and says so. If you want the docking to respect them,
put them in the receptor with `--dock-waters`:

```bash
molechestra all ... --keep-ions --keep-waters site --dock-waters metal   # only the metal's water
molechestra all ... --keep-waters site --dock-waters all                  # all the kept ones
```

With `metal` or `all`, also look at `--metal-water` (below): it decides whether
the first-shell water goes in as H₂O or as hydroxide.

- `none` (default): none, as always.
- `metal`: only those coordinating a **non-bonded** ion from `--keep-ions` (the
  water of a Zn with the 12-6 model, for instance). It is the same first-shell
  criterion `protonate` uses to decide who coordinates that ion: the **per-metal**
  M–O cut-off described below (Zn 2.5 Å, Ca 2.8 Å).
  **Alkali metals (Li, Na, K) do not count**: a crystal Na⁺ or K⁺ **may** come
  from the buffer, from the crystallisation salt or from the cryoprotectant, and
  then its water would block the docking site without being part of any site. It
  is the same list for which `protonate` does not force the state of a donor
  coordinating them. molechestra warns, with a WARNING, **which waters** it left out
  and because of which ion (if an alkali ion had no water nearby, nothing
  changes and it goes to INFO).
  **There are alkali sites that are part of the chemistry** — the allosteric Na⁺
  of a class A GPCR, thrombin's Na⁺, monovalent-activated enzymes —: if that is
  your case, the ion is **structural** and its water comes in with
  `--dock-waters all`. Neither the ion nor the water is lost from the system:
  both go to the MD anyway (`--keep-ions` and `--keep-waters`); what is lost is
  docking resolution.
- `all`: every water from `--keep-waters`.

> **Careful with ligands that coordinate the metal.** With `metal` or `all`, the
> metal-coordinated water is a hard obstacle for Vina (the receptor is rigid): a
> ligand that binds the metal by displacing that water (sulfonamides or
> hydroxamates in carbonic anhydrase, for example) cannot occupy that site. In
> that case do not use `--dock-waters metal` or `all`: leave `none` and let
> `assemble` remove the displaced water.

### H₂O or hydroxide? `--metal-water`

A water **coordinated to a metal** may be deprotonated at physiological pH.
`--metal-water` decides which species each first-shell water comes in as:

- **`auto` (default)**: molechestra decides **only where there is a source** and
  leaves the usual H₂O everywhere else, **warning with a WARNING**. It decides
  two cases:
  - a water **bridging exactly two Zn ions** comes in as **µ-hydroxide** (1 H);
  - a water coordinating no ion comes in as **H₂O** (bulk water does not
    deprotonate at any working pH: there is no discussion there).
- **`h2o`**: all with 2 H.
- **`oh`**: the first-shell ones with 1 H (those coordinating no ion stay H₂O).

> **What this changes and what it does not.** It does not change the Vina score.
> Measured with AutoDock Vina 1.1.2
> (`tools/validation/f157_vina_water_h.py`, acetone at 2.8 Å, n = 1
> geometry): the receptor with the O and **a single** H gives **−0.23245
> kcal/mol, exactly the same value** as with both (with no H at all, +0.27276).
> It is what Vina's typing predicts: donor character is a boolean, so `OA` + 1
> `HD` and `OA` + 2 `HD` are the same type (`XS_TYPE_O_DA`) and Vina does not
> score the hydrogens. What `--metal-water` corrects is **which species is
> declared** — in the receptor, in the log and in the methods section — not the
> affinity. That is why `auto` warns instead of aborting.
>
> **And it does not reach the MD.** `assemble` puts each kept water back as
> `WAT` with the O alone, and tleap rebuilds **two** hydrogens: a bridge
> declared as µ-hydroxide for the docking enters the dynamics as neutral water.
> There is no parameterised OH⁻ residue for the non-bonded model. If what you
> want is a hydroxide in the MD, that goes through `--zn-water oh` (ZAFF
> centre 7) or through `--metal-sites`.

> **Why `auto` does not guess.** The pKa of a coordinated water in a protein
> **is not fixed by the metal: it is fixed by the site**. With the same
> tetracoordinate Zn(II) it is measured at ~7 in carbonic anhydrase II (Avvaru
> *et al.*, *Biochemistry* **2010**, 49, 249−251) and at **9.2** in liver
> alcohol dehydrogenase (Evans & Shore, *J Biol Chem* **1980**, 255, 1509−1514;
> confirmed by Andersson *et al.*, *Eur J Biochem* **1981**, 114, 549−554), that
> is, on either side of pH 7.4: 72 % hydroxide in one and 1.6 % in the other.
> The pKa of the aquo ion in solution is no reference either (9.7 ± 0.6 for Co,
> Fe, Mn, Ni and Zn(II); Purg *et al.*, *Phil Trans R Soc A* **2016**, 374,
> 20160150). It is the same question `--zn-water` answers for the bonded ZAFF
> site, and there it is not guessed either.
>
> **Where the µ-hydroxide comes from.** The **measured** pKa of the
> Zn(II)/Zn(II) bridge of phosphotriesterase is 5.7−6.2 (Aubert, Li & Raushel,
> *Biochemistry* **2004**, 43, 5707−5715), and the authors assign it to the
> hydroxide bridging the two cations. The decision is Henderson−Hasselbalch (OH⁻
> is the majority species if pH > pKa) with the **highest** quoted pKa, 6.8 (a
> biomimetic analogue of a binuclear Zn(II) centre, He & Lippard 2000, cited by
> Aubert 2004): there is no new threshold. With `--ph` below 6.8 the criterion
> does not apply and the decision goes back to the user; the WARNING always
> prints the hydroxide percentage Henderson−Hasselbalch gives at the run's pH,
> so that you can see how tight it is (at pH 7.4 it is 80 %; at 6.9, 56 %).
>
> The H goes on the **outer bisector**, inside the M–O–M plane, which is the
> same vector the bridging water was already oriented with, and gives
> M–O–H = 180° − (M–O–M)/2 ≥ 90° against both ions. That way the three angles at
> the O add up to 360°, i.e. the O is **trigonal planar**, and that is a
> **declared idealisation**: a real µ-hydroxide is pyramidal and its H comes out
> of the M–O–M plane. It is left as it is for three reasons. *How far* it comes
> out of the plane is not a constant of the metal pair: in the best documented
> case it is caused by the hydrogen bond that H accepts (Doyle *et al.*, *Dalton
> Trans* **2006**, 2081−2088, doi 10.1039/b515889c), so there is no transferable
> value. Of that H in a dinuclear site there is **no direct observation**: of
> the 262 neutron structures in the PDB (the PDB only: the CSD was not
> consulted), none has a solvent O bridging two metals with its H/D seen; the 7
> bridging oxygens that do have it are alcohols, with a carbon fixing the side,
> and they all sit 54−72° out of the plane. The price of staying in the plane is
> stated: it is the **extreme** of the range, i.e. a bias towards "less
> pyramidal". And choosing one of the water's two hydrogens would introduce a
> **sign** — which side of the plane the H falls on — that the input does not
> determine and that flips if the order of the two ions changes; the planar
> bisector is the average of those two mirror solutions. All of it measured in
> `test_f191_the_mu_hydroxide_h_lies_in_the_plane_as_a_declared_idealisation`
> and in `tools/validation/f191_neutron_census_mu_oh.py`.
>
> **What is left out and why.** **Ni and Mn**: the bridge is assigned as
> hydroxide in the primary sources (urease, Benini *et al.*, *Structure*
> **1999**, 7, 205−216; arginase, Cama *et al.*, *Biochemistry* **2004**, 43,
> 8987−8999), but there is nothing on the pKa, and using the Zn one would mean
> transferring a number from one metal to another: the source itself measures
> that this moves it by up to **+1.8 units** (Zn→Cd in the same site), three
> times the 0.6 margin available at pH 7.4. If your system is a urease or an
> arginase, set `--metal-water oh` with that citation in hand. **Cd**: measured
> and **ambiguous** (6.4−8.0). **Fe**: the source for the bridge is Fe(III)
> (purple acid phosphatase, Klabunde *et al.*, *J Mol Biol* **1996**, 259,
> 737−748) and the crystal does not give the oxidation state; with Fe(II) the
> bridge is less acidic, so extrapolating would err on the unsafe side. **Cu,
> Co, Mg, Ca and the alkali metals**: no primary source found. Also left out are
> **terminal** water (a single ion) and bridges between **three or more**
> metals.
>
> **What this is NOT.** X-rays do not see those hydrogens, so "assigned as
> hydroxide" is an inference from the structure, not an observation. The only
> direct observation of the hydrogens of a coordinated water — neutron
> diffraction of human carbonic anhydrase II, Fisher *et al.*, *Acta Cryst*
> **D66** (2010), 1178−1183 — sees the Zn solvent as **D₂O** and not as OH⁻, at
> a crystallisation pH > 9 ("the ZS appears to be an H2O and not an OH− as
> expected"); the authors themselves attribute this to H/D exchange and to the
> environment. It does not prove the pKa ≈ 7 wrong, but it does show the matter
> is not settled. That is why the µ-hydroxide comes out with a WARNING that says
> so.

> **Where the hydrogens come from.** They are built by molechestra, not by
> `obabel -h`: the water is TIP3P's (r(O–H) = 0.9572 Å, H–O–H = 104.52°;
> Jorgensen *et al.* 1983), the same geometry MCPB's QM model uses. The
> orientation depends on how many `--keep-ions` ions the water coordinates:
>
> - **It coordinates one:** both hydrogens point **away from the ion** (the
>   metal sits on the extension of the H–O–H bisector), an orientation
>   compatible with the physics: the idealised C2v. What holds without citing a
>   source is that the hydrogens point **away** from the cation (M–O–H > 90°,
>   cation–proton repulsion); that the ion falls *exactly* on the bisector is an
>   idealisation of this repository, but no longer without a contrast: the only
>   direct observation found — neutrons at 1.50 Å (X-rays at 1.3) of copper
>   nitrite reductase, Fukuda *et al.*, *PNAS* **2020**, 117(8), 4071−4077,
>   doi 10.1073/pnas.1918125117, PDB **6L46** — gives Cu–O–D = 131.2°/122.4° for
>   one of the T2Cu waters and 133.9°/90.0° for the other, with this
>   repository's 127.74° between the two values of the first. For the terminal
>   **hydroxide**, the four seen by neutrons in the PDB (6L46 Cu, 5JPR heme Fe,
>   7KKS Mn ×2) give **118 ± 17°** [n = 4], i.e. the 127.74° **inside** the
>   107−142 range. `recprep` controls it with a guard that has no thresholds:
>   every H has to end up **further from the ion than the O** (otherwise it is
>   the cation against the proton) and it aborts if that does not hold. That
>   fixes the M–O–H angle, **not** the rotation about the O–metal axis: what
>   each H accepts is decided by the convention, not by the environment.
> - **It coordinates two** (the bridging water of a dinuclear site:
>   metallo-β-lactamase, arginase, urease, purple acid phosphatase): the H–O–H
>   bisector goes against the **sum of the O→M unit vectors** and the H–O–H
>   plane ends up **perpendicular to the M–O–M plane**, so the hydrogens move
>   away from both ions (M–O–H ≥ 90° against each one, whatever the M–O–M) and
>   the guard is evaluated **against both**. A WARNING says so. That the H–O–H
>   plane ends up perpendicular to the M–O–M one is this repository's **sp3
>   idealisation** (water has its lone pairs in the plane perpendicular to
>   H–O–H, and it is those that attack the metals): it is better founded than
>   the C2v of the single-ion case — the M–O–M angle is set by the crystal —
>   but it **is not a measured datum**: X-rays do not see those hydrogens. If
>   that bridge comes in as a **µ-hydroxide** (the normal case with
>   `--metal-water auto` in a Zn site), the single H goes on that same bisector,
>   but **inside** the M–O–M plane, which leaves the O trigonal planar: a
>   declared idealisation, with the reasons and the sources above.
> - **It coordinates three or more** (uncommon, but real: there are clusters
>   with oxygens bridging more than two metals): the construction is the same,
>   but there is **no geometric guarantee** that two hydrogens can stay at
>   M–O–H ≥ 90° from all of them at once. The WARNING says exactly that, and if
>   an H falls on the side of an ion `recprep` **aborts** instead of accepting it
>   silently. That abort is expected and the message explains what to do: check
>   whether those ions really are first shell (partial occupancies, altloc, a
>   duplicated ion), take the site through `--metal-sites` if the bridge is
>   real, or the detour `--dock-waters none`. A chemical note: a bridge between
>   three metals at pH 7.4 is almost certainly oxo or hydroxide (0 or 1 H), not
>   an H₂O with 2 H; the hydroxide can be requested with `--metal-water oh` (the
>   automatic criterion does not cover three ions), the oxo (0 H) molechestra does
>   not know how to build.
> - **It coordinates none** (typical of `all`): there is no physical axis to
>   orient it, so molechestra uses a **fixed, arbitrary convention** (H–O–H bisector
>   on +x) and warns about it. It is reproducible, it is **not** the crystal's
>   orientation.
>
> This way, two identical runs give the same `receptor.pdbqt` byte for byte (in
> another work directory only the `REMARK  Name = <path>` line that obabel
> copies from the input file name changes). **Reproducible is not stable:** with
> 0 or 1 ion, the rotation of the H–O–H plane about the axis is fixed by a rule
> that looks at the input's coordinate frame, so it is **not invariant under
> rotations**: rotating the structure and then building the hydrogens does not
> give the same as building and then rotating (up to 1.514 Å of RMSD over the 2
> hydrogens, which is the maximum possible), and a 1e-7 Å perturbation can flip
> the plane. In other words: if you re-refine or re-align the input structure,
> the hydrogens change. With a bridging water (2 ions) the frame comes from the
> ions and this does not happen.
>
> `recprep` also aborts if the hydrogens fail three **distance** checks: each H
> at bonding distance from its O (between 0.7 and 2.5 Å), each O with the
> hydrogens it should have (2 for water, 1 for hydroxide), and, if there are 2,
> not overlapping (≥ 0.7 Å; in a real water they are ~1.5 Å apart) — that
> catches, for example, two overlapping crystal waters. The H–O–H angle is
> **not** checked: a linear water would pass. And since `obabel -xr` types by
> geometry over the whole receptor, `recprep` also types the **same receptor
> without the waters** (`receptor_no_waters.pdbqt`) and warns (WARNING, it does
> not abort) if any of them changed the AutoDock type of a protein or cofactor
> atom: C → A is inert for Vina, N → NA is not. The comparison is per atom
> (chain, residue, name), so if obabel re-perceives a residue and changes its
> name or residue name that atom is **left out**: when that happens, a separate
> WARNING says how many were left out, because the check says nothing about
> those.

A water comes in with its two hydrogens, so for Vina it is both a donor and an
acceptor of hydrogen bonds; a hydroxide comes in with only one
(`--metal-water`, above), and is then an acceptor and a single donor. Without
`--keep-waters`, `--dock-waters metal` or `all` stops before starting (there
are no waters to place). The water of a bonded site (ZAFF's WT1, MCPB's) always
goes into the receptor, with the site. The methods section says whether the
waters went into the receptor or not. To change `--dock-waters` on a system that
is already prepared, re-enter with `molechestra all --from recprep -o ...
--dock-waters ...` without `--skip-existing`: it changes the docking and
everything after it.

**Only the oxygen is kept** (crystal hydrogens are almost never there) with
residue name `WAT`, and tleap rebuilds the hydrogens. The background salt never
replaces these waters or those of a metal site: the ions only go into box
waters, chosen with a fixed seed (42), so the same system is always built the
same way. Which waters were replaced is recorded in `salt_placement.json`.

The **counterions** (the ones that neutralise the net charge, which are not the
background salt) can cost a crystal water: tleap puts each one at the point of
lowest potential and, if there is a water there, deletes it. The log names
**which** ones it deleted (with their distance to the nearest crystal ion and to
the ligand), and `salt_placement.json` records how many (`desfase_mol_n`) and
which (`aguas_borradas_addions`). If one of them was in the **first shell of a
metal** (inside the published metal-oxygen cutoff, the same one `protonate`
uses), or if a counterion ends up inside that cutoff of a metal even without
deleting anything, `tleap` **stops**: a counterion would be sitting in the
metal's first shell. The message says which water or counterion and which metal,
and the list is kept in `salt_placement.json` (`contraiones_junto_a_metal`).
`--keep-waters none` is **not** a way out: tleap places the counterions by the
protein, not by the waters, so they land in the same place. A water of the first
shell of a crystal Na+/K+ only gets a warning.

The default is `none`.

> The **oxygen** of every kept water is **position-restrained with the solute**
> (same weight) in the three minimisations, the heating and every equilibration
> stage with weight > 0; in the last, unrestrained stage it is released with
> everything else, so production starts with nothing held. The H are not
> restrained (tleap builds them from the water template), and the waters stay
> `WAT`, rigid like the rest. The reason: a water that leaves the site while
> the protein around it is still held says little about whether it was
> structural (in the 1CA2 control the Zn water left during the second
> equilibration stage in all three replicas). `md-inputs` finds them in the
> prmtop by their coordinates and **stops** if it cannot tell them apart from the
> box waters; their residue numbers go to `crystal_waters.json` and the mask
> becomes `restraintmask='!:WAT,Na+,Cl-|(:306&@O)'`. The GROMACS export cannot
> restrain them (they share the water `moleculetype`) and says so; the OpenMM
> export does.

#### Metals and structural ions

```bash
molechestra all ... --keep-ions                   # Li/Merz 12-6 non-bonded model
molechestra all ... --keep-ions --ion-model 1264  # 12-6-4, with the C4 term
```

Supported (**monoatomic** ions, with their formal charge verified against
`atomic_ions.lib`): `ZN` `MG` `MN` `FE` (Fe³⁺) `FE2` (Fe²⁺) `CU` `CU1` (Cu⁺)
`NI` `CO` `CA` `CD` `HG` `K` `NA`.

**The protonation of the residues that coordinate the ion.** Even when the ion
goes in non-bonded, `protonate` looks at its first shell in the crystal (the
same cut-off as MCPB's generic site, see the box below). A **Cys** coordinating
through SG becomes **CYM**, and a **His** becomes **HIE** if it coordinates
through ND1 or **HID** if it does so through NE2. That wins over PROPKA and over
a `--res-state`, because a hydrogen on the coordinating atom is impossible.
**Asp/Glu** stay deprotonated unless you ask otherwise with `--res-state` (a
protonated carboxylate can coordinate through the carbonyl O). With **Na⁺, K⁺ or
Li⁺** nothing is forced; if what they have in the first shell is an **N or an
S**, a warning is issued as well, because that is usually a crystal assignment
error (a carboxylate O on an alkali ion is normal and is not flagged).

> **Where the first-shell cut-off comes from.** From Harding, M. M. (2006),
> "Small revisions to predicted distances around metal sites in proteins",
> *Acta Cryst.* **D62**, 678–682 (doi 10.1107/S0907444906014594). The
> **metal–O** cut-off is his Table 3 (p. 681), row "Maximum M—O distance
> accepted (Å)", and that is why it depends on the metal:
>
> | Ca | Mg | Mn | Fe | Co | Cu | Zn | Na | K |
> |----|----|----|----|----|----|----|----|---|
> | 2.8 | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 | 2.8 | 3.2 |
>
> In the paper, that row is the threshold with which Harding decides whether a
> **carboxylate** counts as bidentate; molechestra also uses it for water, for the
> backbone carbonyl and for the OH of Ser/Thr/Tyr, for which the paper gives no
> threshold (their mean M–O distances are almost identical, Table 1).
>
> For **N** (2.5 Å) and **S** (2.8 Å) Harding publishes no cut-off; except for
> Ni and Cd (below), in molechestra they **do not depend on the metal**: the usual
> ones are kept, which fall where his Table 4 (p. 682) leaves them plus the
> 0.4 Å with which the paper discards outliers (the largest target M–N distance
> is Mn 2.21 Å and the largest M–S, Mn 2.35 Å; so the 2.8 Å for S exceeds that
> sum by 0.05 Å). For **Ca, Mg, Na and K** Table 4 carries no M–N or M–S value
> at all: there, these two cut-offs have no backing in the source (and Table 1
> gives a CSD mean Na–S of 2.88 Å, above the cut-off).
>
> **The metals Harding does not cover** come from another source of the same
> lineage: Table S1 (supplementary material) of **MESPEUS** — Lin, G.-Y., Su,
> Y.-C., Huang, Y. L. & Hsin, K.-Y. (2024), *Nucleic Acids Res.* **52**(D1),
> D483–D493, doi 10.1093/nar/gkad1009 —, which gives target distances for 40
> metals with their observation counts and **reproduces Harding's Table 4** on
> the nine they share. The cut-off is the largest measured target M–O distance
> (water or carboxylate) **plus those same 0.4 Å**, rounded to one decimal;
> applied to Harding's nine it gives 8 of his 9 cut-offs (it fails on Mn, where
> it would give 2.6 instead of 2.5), so those nine still come from his Table 3.
> Five more metals come in:
>
> | Li | Ni | Cd | Sr | Ba |
> |----|----|----|----|----|
> | 2.4 | 2.5 | 2.8 | 3.0 | 3.2 |
>
> For **Ni** and **Cd** that table also measures N(His) and S(Cys), so for them
> those two cut-offs come from there: Ni N 2.5 and S 2.7 Å; Cd N 2.7 and S
> 2.9 Å (Cd's is **wider** than the global 2.8 Å). Li, Sr and Ba keep the global
> ones, which for them have no backing either.
>
> Of these five, `--keep-ions` and `--dock-waters metal` only reach **Ni and
> Cd**: they are the only ones among the supported ions. **Li, Sr and Ba** only
> come in with `--metal-sites mcpb` (Li is also an alkali metal: even if it got
> there, `--dock-waters metal` would not count it as a site).
>
> **Careful with cut-offs above 2.8 Å** (K and Ba 3.2 · Sr 3.0 · Cd–S 2.9).
> molechestra writes MCPB.py a `cut_off` of 2.8 Å, so a donor that enters the first
> shell above that value **counts for the protonation but MCPB.py will not bond
> it** (a Cys like that ends up CYM, with no bond to the metal). `separate`
> warns about it; if the bond is real, the site is built with `molechestra mcpb` and
> a hand-written input with a larger `cut_off`.
>
> **A metal that neither table covers aborts**, with the metal's name, **what
> datum was looked for and why it is not enough**, and what to do. They are
> **Ag, Al, Au, Cr, Hg, Mo, Pb, Pd, Pt and V** (of the `--keep-ions` ions, only
> **Hg**). The reasons, one by one, are in ANALISIS F190: they range from "the
> source measures no M–O distance at all" (Ag, Cr, Pt) to "the ones it measures
> disagree with each other" (Au, Pb) or "the cut-off that would come out is
> wider than the largest published one" (Hg: 3.3 Å against K⁺'s 3.2 Å, because
> its real coordination is through S).
> It does not abort if there is **none of the atoms that stage decides about**
> within 3.2 Å (the widest published cut-off): there is nothing to decide, a
> warning is issued and it carries on. Note that the metal may still be
> coordinated by atoms that stage does not look at (the backbone carbonyl, for
> instance). If you have a source for that metal, the cut-off is added in
> `metalsites.CUTOFF_O_GENERIC` with the citation.
>
> **Known limitation (axial Cu²⁺).** With 2.5 Å the long axial ligands of
> Jahn–Teller distorted Cu(II) do not come in: Harding himself counts 151
> observations of Cu–OH₂ between 2.10 and 2.91 Å and two Cu–N(imidazole) at 2.23
> and 2.59 Å (footnote to his Table 2, p. 681). Both `protonate` (with
> `--keep-ions`) and `separate` (with `--metal-sites mcpb`) **warn** about
> donors falling between the cut-off and MCPB.py's 2.8 Å `cut_off`, but they do
> not come in: raising the cut-off would change the model's coordination
> number. If one of those really does coordinate, set its state with
> `--res-state`.

Bear in mind that a thiolate next to a 12-6 Cu²⁺ is a poor model of a type 1
copper site, because the Li/Merz parameters are fitted to hydration. The
protonation is correct, but you should expect the site to distort during the MD.

The parameters are **Li/Merz**'s. By default, AmberTools' **general-purpose
12-6** (`frcmod.ions234lm_126_*`: the CM set for most ions and IOD for the
3+/4+). The 12-6 cannot reproduce both the hydration free energy and the
ion–oxygen distance of a multivalent cation at the same time; the **12-6-4**
can, because it adds a C4/r⁴ term representing the polarisation the ion induces
in its environment.

| `--ion-model` | What it is |
|---------------|------------|
| `126` (default) | general-purpose 12-6 (CM; IOD for 3+/4+) |
| `1264` | 12-6-4: LJ from the 12-6-4 set plus the C4 term |
| `hfe` | 12-6 fitted to the hydration free energy |
| `iod` | 12-6 fitted to the ion–oxygen distance |

**With `--ion-model 1264`.** `tleap` loads the LJ parameters of the 12-6-4 set
and then ParmEd's `add12_6_4` adds the C4 term (`LENNARD_JONES_CCOEF`) to the
ions that use those parameters, with the ion–water C4 values of the system's
water model. With TIP3P, SPC/E and TIP4P-Ew those are the crystal 2+/3+ ions
(Na⁺/Cl⁻ stay on Joung-Cheatham). With OPC and OPC3 the monovalents and the salt
come in too, because their Li/Merz set covers them. `validate` aborts if the
prmtop does not carry the C4. Limitations:

- The ion–atom C4 is scaled with the polarisability of each atom type
  (AmberTools' `lj_1264_pol.dat`; Miller 1990 for the force field types), which
  does not carry several common GAFF2 types (`n7`, `n8`, `ns`, `nt`, `c5`, `c6`,
  `op`, `oq`, among others). If the system has one of those, `tleap` aborts and
  says so: molechestra does not invent polarisabilities.
- `analyze` hands cpptraj a copy of the prmtop without the C4 (cpptraj 7.6.2
  crashes when stripping it). The geometry does not change, but the **MM/GBSA
  does not include the C4**: sander with GB ignores it anyway, and it is noted
  in the caveats.
- `export` to GROMACS aborts: GROMACS does not represent the C4. OpenMM does.

**What this does NOT cover.** The non-bonded model leaves the metal as a
particle with its charge and its Lennard-Jones, **with no bonds** to the
protein. It is good for structural ions and for most divalent ions. It is not
good for:

- **Clusters and prosthetic groups** (`SF4`, `FES`, `F3S`, `HEM`, `HEC`…): they
  are not monoatomic ions. Except for Fe4S4 and heme b (below), molechestra detects
  them and aborts. The detection also looks at the **element**: a residue with a
  metal atom stops the run even if its name is on no list. If that group is your
  cofactor, it has to come in with its own parameters
  (`--cofactor-lib`/`--cofactor-prep` + `--cofactor-frcmod`): `param` does
  **not** parameterise it on its own, because GAFF has no types for metals, and
  it aborts explaining why.
- **Catalytic centres** where the metal changes its coordination or oxidation
  state during the reaction. That needs a **bonded model**.

##### The bonded model, with the packages that ship

If the site matches one of the packages that ship, molechestra builds it **bonded**
without being asked (`--metal-sites auto`, the default). Three of them come
from outside and four were derived here with MCPB.py + Psi4 (F260), which the
third row of the table says:

| Site | Package | How it is recognised |
|---|---|---|
| [Fe4S4]²⁺ bound to 4 Cys | Carvalho & Swart 2014 | an `SF4` with a Cys within 2.6 Å of each Fe |
| [Fe2S2]²⁺/⁺ bound to 4 Cys, [Fe3S4]⁺/⁰ bound to 3 Cys | **derived** by molechestra with MCPB.py + Psi4 in the spin states of Carvalho & Swart 2014 (see below) | an `FES` (two Cys per Fe) or an `F3S` (one per Fe) **and** `--fes-state ox` or `red` |
| Tetracoordinate Zn | ZAFF (Peters/Merz 2010) | Cys₄, Cys₃His, Cys₂His₂, CysHis₃, Asp₂His₂, AspHis₃, His₄ or His₃ + water, with N/O within 2.4 Å and S within 2.7 Å |
| P450 heme b: high-spin Fe(III), pentacoordinate, axial Cys | official MCPB.py tutorial (4ZF6; Li and Merz 2016) | a `HEM` with only one Cys over the Fe (S within 2.8 Å, nothing within 2.5 Å on the other side) **and** `--heme-state fe3-hs` |

What each stage does:
- `separate` decides which centre it is and records it in `metal_sites.json`.
- `protonate` renames the coordinating Cys/His/Asp to the package's unit
  (`CYA`…`CYD`, `CY1`, `HD1`, `HE2`…), fixes their state (Cys → thiolate, His
  through ND1 → HIE, through NE2 → HID) and restores the crystal geometry,
  because pdb2pqr may rotate the ring of a coordinating His.
- `recprep` puts the metal in the docking receptor.
- `tleap` loads the parameters and declares each metal–ligand bond.
- `validate` checks that those bonds are in the topology.

```bash
molechestra all ... --structure 2FDN.cif            # ferredoxin: 2 Fe4S4, on its own
molechestra all ... --structure 3KS3.cif --zn-water oh   # anhydrase: Zn-OH-
molechestra all ... --structure 2CPP.cif --heme-state fe3-hs   # P450cam with camphor
molechestra all ... --keep-ions                     # the Zn NOT bonded even though ZAFF covers it
molechestra all ... --metal-sites off               # no bonded sites (it stops at the metal)
```

Worth knowing:
- **The Fe4S4 is [Fe4S4]²⁺.** It is no good for the reduced cluster or for an
  oxidised HiPIP, and molechestra says so.
- **Zn with 3 His + water:** the crystal does not show whether the water is H₂O
  or OH⁻, so you have to say which with `--zn-water`. In carbonic anhydrase at
  pH ~7, the active form is the hydroxide.
- **Two HID in the same site** (centres 6, 7 and 9): ZAFF distinguishes them.
  molechestra puts first the one forming a backbone hydrogen bond with the HIE, which
  is ZAFF's criterion (in the anhydrase, His94). If neither does, it assigns
  them in sequence order and says so.
- **The heme needs `--heme-state`.** The crystal shows neither the charge nor
  the spin of the Fe (and X-rays can reduce it during the measurement), so a
  `HEM` without that flag stops the run and the message says which axial ligand
  it found. The four states: `fe3-hs` (high-spin Fe(III), sextet), `fe3-ls`
  (doublet), `fe2-hs` (quintet) and `fe2-ls` (singlet). With published
  parameters there is **only** the pentacoordinate P450 with `fe3-hs` (the
  substrate-bound form, like 2CPP); the P450 with the axial water (the resting,
  low-spin form), the globins (proximal His, with or without water) and the
  bis-His cytochromes go through MCPB.py (`--metal-sites mcpb`, below). With a
  ligand on the Fe (O₂, CO, CN⁻, the substrate: any heavy atom other than water
  within 2.8 Å) or a heme c (bound through thioethers) it stops: that needs a
  hand-written MCPB input. The P450 package also stops if there is an N, O or S
  within 2.8 Å of the Fe off the axis: it could be a sixth ligand and the
  package is pentacoordinate.
- **The P450 heme is a transfer**, like ZAFF: the parameters are those of the
  tutorial's 4ZF6 P450 and `separate` prints the crystal's Fe–ligand distances
  next to the model's (in 2CPP: Fe–S 2.20 Å against 2.32). It requires ff14SB
  and TIP3P water (the Fe's Lennard-Jones is Li and Merz's for TIP3P); with
  anything else it stops. The heme's GAFF types are renamed so that the GAFF2 of
  the rest of the system does not overwrite them: the values are those of the
  tutorial's official prmtop, unchanged.
- **The packages ship corrected** with respect to what is distributed: see
  `cofactors/published/metal/README.md`. If the tutorial's ZAFF is used as is,
  it changes the Lennard-Jones of every Asp and Glu in the protein.
- **What is not published still aborts** and the message says why. If it is a
  monoatomic metal (pentacoordinate Zn, Cu, Fe, Mn, Co, Ni…), the way out is
  MCPB.py (next), as it is for a heme b with another axial ligand or another
  state. For the other hemes you need your own parameters or `molechestra mcpb`
  with a hand-written input.
- **Fe2S2 and Fe3S4 need `--fes-state ox|red`.** `ox` is [Fe2S2]²⁺ (S = 0) /
  [Fe3S4]⁺ (S = 5/2); `red` is [Fe2S2]⁺ (S = 1/2) / [Fe3S4]⁰ (S = 2). The
  crystal does not show the redox state, so an `FES` or `F3S` without the flag
  stops and says so (with `--ignore-het` it is left out, with a warning). One
  value applies to every FES/F3S of the system. These parameters are **not
  published**: Carvalho & Swart give only the Fe–S bond constants, the atom
  types and the Fe charges, so molechestra derived the whole site (charges, bonds,
  angles) with MCPB.py + Psi4 at B3LYP/6-31G\*, on the clusters of two
  high-resolution ferredoxins (1CZP for Fe2S2, 7FD1 for Fe3S4; the crystal of
  the paper, 1ZOY at 2.4 Å, has distorted clusters), as a broken-symmetry determinant in
  their spin states. Like the Fe4S4 and ZAFF, it is a **transfer** to your
  protein, and the log prints the crystal Fe–S distances next to the
  model's. It requires ff14SB and TIP3P. The derived [Fe3S4]⁺ package keeps
  the gas-phase Fe–S–Fe angles of its QM model: in a 3 × 10 ns MD of 6FDR the
  Fe–Fe distances end 0.13–0.25 Å longer than in the crystal (Fe–S within
  0.06 Å; the published Fe4S4 package shortens them by 0.06–0.17 Å in the same
  test). Do not use it where intra-cluster distances below 0.3 Å matter (F310).
  The [Fe3S4]⁰ package (`red`) has the same limitation and one more: the
  extra electron sits on the Fe pair bound to the 1st and 2nd Cys (Cys 8 and
  16 of 7FD1), whose Fe–SCys bonds come out 0.18–0.20 Å longer than in the
  crystal; the lone Fe(III) is the Fe of the 3rd Cys, which is our choice,
  not a published assignment (`separate` names it in the log). It has not
  been run in MD yet (F340). The [Fe2S2]⁺ package (`red` on an `FES`) puts
  the Fe(II) on the Fe of the 1st and 2nd Cys (Cys 41/46 of 1CZP); its Fe(II)
  bonds come out longest, Fe–SCys up to 0.20 Å over the oxidised crystal it
  was derived from, and the Fe–Fe implied by its angles 0.20 Å over it. It
  has not been run in MD yet (F385).
- **Which crystal atom gets which parameters (Fe2S2/Fe3S4).** The derived
  model is asymmetric: each Fe, sulfide and Cys unit has its own charges and
  bond lengths. `separate` assigns them by the protein environment, not by
  the cluster geometry: the Cys bound to the cluster are taken in sequence
  order and the k-th one plays the k-th Cys of the derivation (Cys 41, 46,
  49, 79 of 1CZP; Cys 8, 16, 49 of 7FD1); each Fe gets the Fe of the model
  whose Cys sit at the same positions; the sulfides follow their bonds and,
  in the Fe2S2, their handedness. The log lists each Fe with its Cys. If the
  Cys are shared among the Fe in another pattern, or come from two chains,
  `separate` stops and shows both patterns: give the Cys of your structure in
  the order of the derivation Cys with `--fes-cys CHAIN:NUM,...` (repeat the
  flag for each cluster), e.g. `--fes-cys A:39,A:44,A:47,A:77`. Sequence
  order is not a homology test: a cluster from another fold with the same
  binding pattern is assigned by order all the same, and `separate` warns
  when the spacing of the Cys differs from the derivation's. A `--fes-cys`
  that names no Cys of a cluster, or two for the same cluster, stop
  `separate`.
  The derivation, the comparison with the published bond constants and the
  choices made are in `cofactors/published/metal/README.md`. A package that
  has not been derived yet (no `site.json` in its folder) stops with that
  reason.
- **Broken symmetry in `molechestra mcpb`.** For other antiferromagnetically
  coupled sites, the MCPB input accepts `broken_symmetry <high-spin
  multiplicity> <Fe> [<Fe>…]` (MCPB.py ignores it): the Fe are 1-based, in the
  order they appear in the QM model, and their spins are flipped from the
  high-spin solution. Every SCF (optimisation, Hessian, ESP) starts from that
  guess and is checked for the requested spin signs.

##### Verified with a real metalloprotein

Carbonic anhydrase II (3KS3), with its catalytic Zn²⁺ coordinated by three
histidines:

```
separate: centre on residues A:94, A:96, A:119 (30 heavy atoms)
separate: KEEPING 2 crystallographic water(s) out of 481 (radius 5.0 A)
separate: KEEPING 1 structural ion(s): ZN x1 (Zn2+) (formal charge +2)
tleap   : Total unperturbed charge: 2.000000 | Errors = 0; Warnings = 0
prmtop  : 30704 atoms | ZN: 1 | WAT: 8882 | Cl-: 2
```

##### Parameters you provide (outside the library)

Some published sets cannot travel with molechestra because they are not free (for
example the P450 heme with O₂ or compound I of Shahrokh et al., *J. Comput.
Chem.* 33 (2012) 119, doi:10.1002/jcc.21922, whose supplementary material is
not downloadable without registration). If you have the files,
`--metal-site-params DIR` uses them. `DIR` holds your `.mol2`/`.frcmod` and a
`site.json`:

```json
{"name": "p450-dioxy",
 "citation": "Shahrokh K, Orendt A, Yost GS, Cheatham TE III. J Comput Chem 33 (2012) 119-133",
 "doi": "10.1002/jcc.21922", "state": "Fe(II)-O2", "charge": -3, "gaff": "gaff",
 "frcmod": ["DIOXY.frcmod"],
 "atom_types": [["fe", "Fe", "sp3"], ["oa", "O", "sp2"], ["ob", "O", "sp2"]],
 "units": [{"unit": "HEM", "mol2": "HEM.mol2", "from": ["A:417", "A:418"]},
           {"unit": "CYP", "mol2": "CYP.mol2", "residue": "A:357"}],
 "bonds": [["CYP@SG", "HEM@FE"]]}
```

- `from`: the HETATM groups of the crystal that make a unit (the heme and its
  O₂ in one unit); `residue`: the protein residue a unit replaces.
- `charge`: the total charge of the state you declare; the charges of the
  `.mol2` have to add up to it (DIOXY: HEM −2.5336 + CYP −0.4664 = −3).
- `gaff`: which GAFF your lower-case types are from. With `"gaff"` (GAFF 1)
  molechestra renames them (the rule of the 4ZF6 package, skipping names already
  used by 4ZF6 or Lipid21) and copies every line of `gaff.dat` for those types,
  wildcards included (no `parmchk2` analogies), because GAFF 1 and GAFF2 share
  names with different values and molechestra loads GAFF2. Checked on Shahrokh's
  DIOXY heme: bonds, angles, dihedrals, impropers, charges and LJ identical to
  the same heme built with `leaprc.gaff`. A user `.frcmod` line made only of
  ff14SB-like (upper-case) types stops the run: it would change the whole
  protein.
- `atom_types`: element and hybridisation of any type that is neither GAFF nor
  ff14SB.
- `gaff_dat` (optional, with `"gaff"`): the `gaff.dat` your parameters were
  derived with. Without it the installed one is used and the run warns:
  between GAFF 1.4 (2010) and 1.81 (2017), 68 of the 76 bonds and 100 of the
  130 angles of Shahrokh's heme change (up to 8.6° in the porphyrin angles).

`separate` checks that the heavy atoms of each unit are exactly those of the
crystal (name and element), that every bond between heavy atoms of the `.mol2`
is a bond in the crystal, that the charges add up to `charge`, and that every
type has an element; it copies the files into the work directory and `methods` cites the
source with "provided by the user, not distributed with molechestra" and the sha256
of each file. molechestra does not validate the science of those parameters: that is
on the publication you cite. Shahrokh's supplementary carries the three files
(`HEM.mol2`, `CYP.mol2`, `*.frcmod`) per state as text inside a Word document;
copy each block into its own file keeping the lines whole (an automatic text
conversion breaks them). In the DIOXY `HEM.mol2`, by its own coordinates,
`O2A` is an oxygen of CGD and `O1D` one of CGA: swap those two names in your
copy (molechestra stops and says so if you do not). Verified on 1DZ8 (P450cam with
O₂, chain A) with the GAFF 1.4 `gaff.dat`: `validate` OK, and the site is
identical, term by term, to the one built the authors' way with `leaprc.gaff`.

##### Without a package: MCPB.py with Psi4

MCPB.py (AmberTools; Li and Merz, 2016) builds the bonded model of **any** metal
site, but it only knows how to ask Gaussian or GAMESS-US for the quantum
chemistry, and neither is freely downloadable. molechestra does that part with
**Psi4** (the same `molechestra-qm` env as the RESP charges) and hands MCPB the files
in the format it expects from Gaussian. MCPB's steps do not change.

```bash
# the Zn of carboxypeptidase (bidentate Glu: ZAFF does not cover it)
molechestra all ... --structure 5CPA.cif --metal-sites mcpb

# thermolysin: the catalytic Zn bonded, the 4 structural Ca non-bonded
molechestra all ... --structure 8TLN.cif --metal-sites mcpb --mcpb-metals ZN --keep-ions

# a transition metal: you have to give the charge and the multiplicity
molechestra all ... --metal-sites mcpb --metal-charge CU=2 --metal-spin CU=2

# a heme b without a package: charge and spin go with --heme-state
molechestra all ... --structure 1A6K.cif --metal-sites mcpb --heme-state fe3-hs   # metmyoglobin
molechestra all ... --structure 1PHC.cif --metal-sites mcpb --heme-state fe3-ls   # resting P450
```

What it does:
- `separate` records the metal and its first shell (the atoms within 2.8 Å,
  waters included).
- `param` builds the MCPB input, runs step 1, the QM with Psi4 (B3LYP/6-31G\*:
  optimisation of the small model, its force constants and the electrostatic
  potential of the large model) and steps 2, 3 and 4. It then translates MCPB's
  names (`HD1`, `GU1`, `ZN1`…) into the system's residues.
- `tleap` loads MCPB's units and frcmod and declares the metal's bonds.
  `validate` checks that they are there.

Worth knowing:
- **This is real QM: from one to several hours** with 16–24 cores. The result is
  **stored in the library** and is not repeated: the second time the same
  protein is prepared (another substrate, another pool) it takes seconds.
- **Cores:** the QM uses `--resp-cores` (default: all but two). On a shared
  machine it is worth fixing it.
- **Constants without physical meaning stop the run.** If a bond to the metal
  comes out with a zero or negative force constant, `param` stops and says so.
  This happens when the gas-phase optimisation deforms the site (in 5CPA, an O
  of the bidentate Glu went out to 3.06 Å) or when the Hessian is requested
  without optimising (`--mcpb-no-opt`), away from a minimum. The way out is
  `--mcpb-fc empirical`: MCPB's empirical constants, with the crystal's
  distances. The QM already done in the folder is not repeated.
- **Waters on the metal.** MCPB does not write the H–O–H angle of a ligand water
  (TIP3P does not have one), so molechestra fills it in and records it in the frcmod.
  Where it comes from is chosen by `--mcpb-water-angle`, and **the default
  follows the mode**:
  - with the small model **optimised**, by the same Seminario method and the
    same Hessian as the rest of the site (there the Hessian is at a stationary
    point, Seminario is legitimate and it also includes the metal);
  - with `--mcpb-fc empirical` **and** `--mcpb-no-opt`, the `hw-ow-hw` of
    `gaff2.dat`, read from the environment's file. In that mode the Hessian
    would be at a non-stationary point (it is the one that in 5CPA left a Zn–O
    with a negative constant) and the empirical constants do not need it for
    anything else, so molechestra **skips the whole QM of the small model**: it only
    computes the electrostatic potential for the charges.

  The explicit flag forces either of the two in any mode, and `methods` says
  which was used. The choice is not about precision: both options fall within
  the spread of AMBER's own files for that term (`frcmod.spcfw` 37.95;
  `gaff2.dat` 56.51; `parm99EP` and `frcmod.tip4pfb` 100.0 kcal/mol/rad²) and
  the model's equilibrium H–O–H changes by half a degree between them. What
  decides is the failure mode.
  Note how much this choice weighs: the term that governs the orientation of the
  water on the metal is not the H–O–H but the two Zn–O–H, and those are
  **idealised by EZAFF** to the coordination number's value (120° with three
  ligands) when they deviate by more than 5° from the crystal. In 5CPA the
  crystal's Zn–O–H is 127.73° with the Zn in the HOH plane (2×127.73 + 104.54 =
  360.00) and the frcmod ends up with 2×120 + 104.5 = 344.5: the equilibrium
  model takes the Zn out of that plane. That is MCPB behaviour upstream, not
  molechestra's.
- **Reusing a site in another protein: `--mcpb-reuse-similar`.** Every stored
  site carries its **chemistry**: metal, charge, multiplicity, each ligand with
  its atoms (a bidentate Glu is not a monodentate Glu) and the waters. If
  another protein has a site with the same chemistry, with this flag molechestra
  reuses it without QM: it places MCPB's units on the new residues, takes the
  geometry of the metal and the water from the new crystal and joins the new
  neighbours. It is a parameter transfer between proteins, like ZAFF's centres,
  and `methods` declares it. It requires the same protonation state of the
  ligands; if it does not match, it aborts. Without the flag, molechestra only warns
  that such a site exists and computes from scratch. A system with more than one
  MCPB site is not transferred.

  **What is transferred depends on the force-constant method.** The empirical
  constants are a function of the site's distances, so transferring them would
  impose the old geometry on the new system: between 5CPA and 1M4L that gave
  constants from −25 % to +72 % and even inverted which of the two oxygens of
  the bidentate Glu is closer. With `--mcpb-fc empirical`, therefore, only the
  **charges** come from the stored site (which are the expensive part: they are
  the ESP, ~57 min) and the constants are **recomputed with the new system's
  geometry**, which needs no QM. With Seminario there is no way to recompute
  them without QM and everything is transferred, just as with ZAFF. Since the
  charges go by atom type, molechestra compares the retyping of the two sites and
  aborts if it does not match, and warns how much the two first shells differ
  (the charges were fitted on the donor's geometry). Transferring in empirical
  mode with `--mcpb-water-angle seminario` and a ligand water stops up front:
  that angle would need the new system's Hessian, which is not computed.
- **Partial Hessian.** The Seminario method, which MCPB uses, only needs the
  constants that involve the metal. molechestra computes only the rows of the metal
  and of its ligands: in the official tutorial's model (1OKL) that is 36
  gradient calculations instead of 456. With the tutorial's Gaussian Hessian,
  trimmed this way, MCPB gives a frcmod **identical** to the one from the full
  Hessian. First a reference SCF is run at the undisplaced geometry
  (`mcpb/psi4/ref/`) and every displacement starts from those orbitals: they all
  stay in the same electronic state, which matters for open-shell metals such as
  high-spin Fe(III). If a run is cut short, resuming with `--from param` does
  not repeat the already converged reference.
- **Stability of the open-shell state.** With an open-shell metal, the
  reference SCF and the SCF of the ESP get the Psi4 stability analysis, and an
  unstable state stops the run. That analysis is an iterative (Davidson) solve
  that can take as long as the SCF itself. Its iteration limit is
  `--mcpb-stability-maxiter` (Psi4's `SOLVER_MAXITER`; default the Psi4 value,
  100). If it does not converge, `param` stops and says so, with the last
  residual; the converged orbitals of the reference (or of the ESP) are kept,
  and resuming with `--from param` and a larger `--mcpb-stability-maxiter`
  starts that SCF from them instead of redoing it from scratch (with the same
  limit it refuses: it would fail the same way). The broken-symmetry SCF of an
  iron-sulfur site uses the same limit, but it is redone on resuming. Raising
  the limit does not change a result that converges, only how long the analysis
  may try.
- **SCF convergence aids.** If an SCF of the QM (optimisation, reference,
  Hessian displacement, ESP, broken-symmetry guess) runs out of iterations,
  molechestra retries it before stopping, one aid at a time and with the same
  iteration limit: SOSCF with Psi4's defaults, then 20 % damping (both from the
  orbitals of the last iteration), then a level shift of 5.0 with cutoff 1e-2
  (the values the Psi4 manual calls reasonable), only when the SCF started from
  scratch (SAD or the raw broken-symmetry guess): from converged orbitals the
  shift would never act and the step is skipped. The 20 % has no published
  value behind it; it is a choice of molechestra. The aids change how the SCF gets
  to its solution, not the solution: a rescued SCF goes through the same checks
  as any other (stability analysis, Fe spin signs, that it really read the
  orbitals, the same convergence thresholds). A rescued Hessian displacement is
  checked further: the stability analysis for an open-shell metal, the same Fe
  holding the largest and smallest spin as in the reference for a
  broken-symmetry site, and, for any metal, that the energies and gradients of
  its ± pair agree no worse than those of the pairs that needed no aid; if not,
  `param` stops. A rescued optimisation turns the comparison of its final
  energy with the reference into a warning. A rescued reference or ESP that
  landed on another stable state cannot be told apart; its energy and ⟨S²⟩
  are in the log. Every step is in the worker output
  (`mcpb/psi4/<step>/*.stdout`), in its result (`ayudas_scf`) and as a warning
  in the log. In the worst case a hopeless SCF costs four times the iterations
  before stopping. `--mcpb-no-scf-aids` turns
  the ladder off. To set the values yourself, put
  `psi4_scf_options key=value …` in the MCPB input (only convergence aids:
  `soscf`, `soscf_start_convergence`, `soscf_max_iter`, `level_shift`,
  `level_shift_cutoff`, `damping_percentage`, `damping_convergence`, `maxiter`,
  `diis_max_vecs`); they apply to every SCF, with or without
  `broken_symmetry`, and win over the ladder.
- **Charge and spin:** Zn, Mg, Ca, Cd and Hg have +2 and a closed shell by
  default. For Fe, Cu, Mn, Co and Ni you have to give them (`--metal-charge`,
  `--metal-spin`), because the crystal does not say. With more than one
  open-shell metal in the same protein, molechestra aborts: the coupling between them
  cannot be decided on its own.
- **`--mcpb-metals ZN`** sends only that element to MCPB; the rest of the metals
  follow `--keep-ions` (non-bonded) or abort.
- **Heme b.** With `--metal-sites mcpb` and `--heme-state`, the Fe goes in as an
  ion and the porphyrin as an organic residue: `param` adds its hydrogens (with
  the geometry of the published heme template), builds its `.mol2` with
  antechamber (GAFF2, AM1-BCC with charge −4: porphyrin and both propionates
  deprotonated, as in the official tutorial) and tells MCPB to use GAFF2. The
  charges of the whole heme are readjusted afterwards by MCPB's RESP. A water on
  the Fe goes in as neutral H₂O, with a warning. A heme site is not transferred
  with `--mcpb-reuse-similar`. **Status:** this path has not yet reached
  `validate` on a real system. What is verified is the MCPB input.
- **Heme c** (`HEC`, bound to the two Cys of the CXXCH motif by thioethers).
  There are no published parameters in molechestra for it (the review is in
  `cofactors/published/metal/README.md`), so without `--metal-sites mcpb` it
  stops and says so. It needs the **mmCIF** of the entry: the two thioethers
  are read from its `_struct_conn` (CAB–SG and CAC–SG to two Cys), never
  guessed from the geometry. The heme unit ends at CAB/CAC and both Cys stay
  whole in the chain; the SG–CAB and SG–CAC bonds are declared in tleap. The
  two Cys enter the MCPB QM models as site residues (`additional_resids`), so
  the heme is fitted with the real thioethers (as in Henriques et al. 2013)
  and the Cys get RESP charges and their own units. The SG–CAB terms come
  from `parmchk2` on a fragment with the real types, filtered like a modified
  residue: they are GAFF2 analogies, and `methods` says so. The axis (His/Met
  in cytochrome c, His/His in multiheme cytochromes) and the state follow the
  heme b rules (`--heme-state`; ferricytochrome c is `fe3-ls`).
  **Multiheme:** if all the hemes c are equivalent (same Fe state, same axial
  ligands by role, both thioethers, same atoms), the QM is done for one of
  them (`--heme-reference A:110`; by default the first in the order of the
  structure) and its parameters go to the others, as with ZAFF; `param` prints the
  Fe–ligand distances of each heme against the computed one and `methods`
  declares the transfer. Non-equivalent hemes abort. With `--chains`, a heme
  c whose two Cys are in a dropped chain goes away with it.

  **`--chains` and bonded sites, the general rule.** A bonded metal site is
  **not built** when any of the residues that coordinate it lives in a chain
  that `--chains` leaves out, and molechestra says which one and why
  (`HEC A105: it is coordinated by a residue of a chain that --chains
  discards`). Building it would declare a bond to a residue that is not going
  to be in the system. This holds for every route: the published packages, the
  monatomic metals that go through MCPB.py, and the hemes (F414). Two ways out:
  add that chain to `--chains`, or drop the site with `--ignore-het` — the
  second one carries on **without** the site, which for a cytochrome means a
  protein without its heme and with the Cys of the CXXCH motif left as ordinary
  cysteines, so it is only sensible when that is what you want.

  ```
  molechestra all --structure 1HRC.cif -o w_1HRC --no-cofactor --smiles CCO \
    --center-on residues --center-residues A:80 \
    --metal-sites mcpb --heme-state fe3-ls --mcpb-no-opt --resp-cores 10
  ```
- **Fe2S2 and Fe3S4** do not go through `--metal-sites mcpb`: they have their
  own derived packages (`--fes-state`, above).
- **Other clusters, other hemes and metals coordinating the ligand or the
  cofactor** are not automated. For those cases,
  `molechestra mcpb --mcpb-input site.in` runs the whole of MCPB (steps 1, QM, 2, 3
  and 4) on a hand-written input.

**How close it is to Gaussian.** It was compared against the official MCPB
tutorial (1OKL, the anhydrase Zn with an inhibitor), with the same models and
the same geometry:

| What | Psi4 against Gaussian |
|---|---|
| RESP charges with the ESP on the same points | RMS 0.0014 e; Zn +0.445 against +0.434 |
| RESP charges with Psi4's own grid | RMS 0.042 e; the inhibitor's buried S changes most |
| Metal–ligand bond constants | between −0.3 % and −4 % |
| Metal angle constants | between +0.4 % and +9 % (mean over all: 4.7 %) |

The bridge itself is equivalent: with the same potential, the charges agree.
What is left are differences between the QM programs: the ESP grid points in the
charges and, in the constants, the DFT integration grid and the finite
difference Hessian (Psi4 has no analytic B3LYP Hessian). The angle constants
come out somewhat stiffer than with Gaussian.

##### Verified with 5CPA

Carboxypeptidase A (5CPA): Zn²⁺ with His69, the bidentate Glu72, His196 and a
water. With gas-phase optimisation the small model deforms, and the Hessian at
the crystal geometry gives a negative Zn–O constant; what works is this:

```bash
molechestra all --structure 5CPA.cif ... --metal-sites mcpb --mcpb-no-opt \
  --mcpb-fc empirical --resp-cores 20
```

```
mcpb    : Partial Hessian: 11 active atoms out of 47 -> 66 B3LYP/6-31G* gradients
mcpb    : QM with Psi4 done: 47264 ESP points, 57.4 min
frcmod  : Zn-ligand k = 22.0 to 56.5 kcal/mol/A2, r0 = 2.049 to 2.307 A (the crystal's)
frcmod  : HW-Y5-HW 48.09 104.54 (Seminario)
mcpb    : Y2-M1 (Zn-O, r0 2.18 A) and Y3-M1 (2.31 A) OUTSIDE the table (1.860-2.112 A)
validate: net charge = 0.0000 | NATOM prmtop=37856 inpcrd=37856
validate: WAT=10996 Na+=30 Cl-=34 | salt=151.42 mM (requested 150.0)
validate: the 12 declared inter-residue bond(s) are in the topology.
validate: OK - consistent system
```

**Both** constants of the bidentate Glu72 (Zn–OE1 at 2.18 Å and Zn–OE2 at
2.31 Å) fall outside EZAFF's Zn–O table (1.860–2.112 Å) and are extrapolations:
molechestra warns about both and `methods` declares them. The warning also says which
way it fails: the `a·e^(−b·d)+c` fit of the Zn–O table has asymptote **+15.0
kcal/mol/Å²**, so beyond the table it **saturates** instead of continuing to
fall, and **overestimates** the stiffness of a long bond. (The Zn–N and Zn–S
tables have negative asymptotes, −4.6 and −1.5: there a large enough r0 would
give k ≤ 0, which the guard aborts on.) `validate` flags three cis peptide bonds
without proline (Ser197–Tyr198, Pro205–Tyr206, Arg272–Asp273): they are like
that in the crystal (omega −7.8°, 3.0° and −6.0°), they are not an artefact.

---

### 7.4 Chain gaps: rebuilding them instead of papering over them

A crystal almost always has loops without density. Without rebuilding them,
every option is bad: leaving them (tleap joins the ends with a ~10 Å stretched
peptide bond, and `validate` stops it), `--on-gaps ter` (two charged termini end
up **in the middle** of the protein) or `--on-gaps abort`.

```bash
molechestra all ... --on-gaps model              # rebuilds the short internal ones
molechestra all ... --on-gaps model --max-gap 6
```

**Internal** gaps of up to `--max-gap` residues (10 by default) are modelled.
Terminal stretches and long gaps are **not**: they are usually intrinsically
disordered regions, unexpressed domains or purification tags, and a model of 30
invented residues is worse than the gap.

If an **internal** gap longer than `--max-gap` is left (in the chains you asked
for with `--chains`), `separate` **stops** and gives you the options: raise
`--max-gap` up to that length (checking the model), `--on-gaps ter`, or model it
with another tool.

The rebuilding happens in `separate`, on `full.pdb` and **before** protein and
cofactor are split: the new residues have to go through `protonate` like any
other. The original structure is kept as `full.pdb.pre-loops`. Two practical
consequences:

- **it cannot be applied by re-entering at a later stage**: `--on-gaps model`
  with `--from placepose` does nothing, because `separate` has already run. You
  have to prepare from the beginning (and therefore dock again);
- **a system keeps its loop**. The first run that models it keeps the model in
  the work dir (`loops_model.pdb`) with its provenance (`loops_model.json`, and
  `modeled_loops.provenance` in `state.json`: sha256 of `full.pdb` before the
  loops, `--max-gap`, attempts, PDBFixer seed, PDBFixer/OpenMM versions). Every
  later run of `separate` on that work dir **reuses** it instead of modelling
  again, and says so in the log. If the input structure or `--max-gap` changed,
  the loop is modelled again and a WARNING says what changed. A change of the
  PDBFixer/OpenMM versions or of the CPU thread count does **not** re-model:
  the model is reused and the WARNING says which of them differ from the
  current stack. A reused model still goes through the long-gap check against
  the `--chains` of the current run: if a chain you now keep has an internal
  gap longer than `--max-gap`, `separate` stops as it does when modelling.
  `--remodel-loops` throws the kept model away and builds a new one. If
  `loops_model.pdb` was edited by hand, `separate` stops: pass the edited
  structure as `--structure` instead;
- **the loop depends on the machine**. PDBFixer runs a short Langevin dynamics
  when the new atoms clash, and OpenMM places the hydrogens of the refinement
  at random positions; molechestra seeds both (42, attempt i uses 42 + i) and runs
  OpenMM on one CPU thread (with more, its minimisations are not repeatable),
  so the same machine and the
  same PDBFixer/OpenMM give the same loop. Another machine or another OpenMM
  version gives another loop (measured on 3ZDN, ANALISIS.md F556): that is why
  the model is kept instead of rebuilt. If you are going to **compare** two
  systems — two ligands, two enantiomers, holo against apo — they have to
  share **one** loop, or the difference you measure will include the
  difference between the two loops. Prepare one in full and build the other by
  copying it and re-entering at the stage where they start to differ:

```bash
molechestra all -o systems/A --structure X.cif --smiles '<A>' --on-gaps model [...]

mkdir -p systems/B
find systems/A -maxdepth 1 -type f -exec cp {} systems/B/ \;
molechestra all --from ligprep --force -o systems/B --smiles '<B>'
```

You check it with `md5sum systems/{A,B}/protein_amber.pdb`: they have to match.
If system B has to start from `separate` (for example with another box), copying
`loops_model.pdb` and `loops_model.json` from A into B's work dir is enough:
with the same structure and `--max-gap`, B reuses A's loop.

And the modelled loop has to be **declared in methods** — `molechestra methods` does
that: it says the loop is a single model refined on the protein alone (no
cofactor, ligands, water or metals), how many attempts and which seeds, the
geometry check, that the loop conformations were not sampled, and that the
model is kept in `loops_model.pdb` and reproducible only on the same machine
and software.

**Each loop is refined and checked before going on.** PDBFixer does not impose
chirality or the trans peptide bond: its raw models usually bring **D** amino
acids and **cis** peptide bonds, which minimisation does not fix, and the MD
dies at the first step of `heat` (`illegal memory access`). That is why
`separate`:

1. builds 8 models with PDBFixer (seeds 42 to 49);
2. refines each one with OpenMM, moving only what PDBFixer added (the loop and
   the side chains it completed) with L-chirality and trans-omega restraints;
3. checks the result: no D amino acids, no cis peptide bonds without proline, no
   Ile/Thr with an inverted CB, no clashes and no junction peptide bond left
   strained by 10 kcal/mol or more (a bond the minimisation could not close;
   one merely beyond 5 σ of its crystallographic value is written down and the
   model is kept). If PDBFixer named the methyls of
   a Leu/Val the wrong way round (CD1/CD2, CG1/CG2), it uncrosses them on its
   own: the energy is the same, but tleap places the hydrogens by name and would
   overlap them;
4. keeps the **lowest-energy** one that passes, and records it in `state.json`
   (`modeled_loops.qc`).

If none of the 8 passes, `separate` **aborts** and suggests alternatives: better
to stop there than on the GPU. It is slow (OpenMM runs on one thread so that
the model can be repeated): about 15 minutes for the 8 residues of 3ZDN on
one core of the GPU station. It is done once per system: later runs reuse the kept
model.

As a last barrier, `validate` checks the final topology: D amino acids, inverted
Ile/Thr, Leu/Val with crossed methyls or overlapping atoms (< 0.7 Å, or < 1.5 Å
between two heavy atoms) **abort**, and cis peptide bonds without proline give a
warning (some are real: look at them in the crystal). Overlaps are measured with
the periodic images of the box in the inpcrd (rectangular box or truncated
octahedron), so two atoms facing each other across a face of the box count. One
exception only warns: two heavy atoms of the bulk solvent (box water or salt
ions, not kept crystal waters) between 0.7 and 1.5 Å apart through a face.
`solvateOct` leaves such water pairs at the faces of the octahedron, and the
minimisation, where the bulk solvent is unrestrained, separates them. If the D
amino acids are
real, for example a peptide with D amino acids, `--allow-bad-geometry` lets it
carry on.

The same stage also looks at how **strained** each bond is. There used to be a
blind band: a bond was only rejected above 2.5 Å (an impossible bond, almost
always a chain gap) or below 0.7 Å (an atom on top of another one). In between,
a peptide bond of 1.02 Å — the normal one is 1.335 — went through without a
word. The criterion is not a table of ideal lengths but the energy the force
field itself puts on the bond, `E = k (r − r0)²` with the `r0` and `k` of your
own prmtop, so it covers every bond of every force field and invents nothing.
10 kcal/mol or more **aborts** (escape hatch: `--allow-strained`); that is 34
times the thermal energy of a stretching mode at 300 K, and 0.14 Å on a peptide
bond.

Two kinds of bond only **warn**. One is a bond **to a hydrogen**: SHAKE holds it
at its equilibrium length and the minimisation runs first. The other is a bond
**between two residues that is not the backbone peptide bond** — a disulfide, a
metal–ligand bond of a bonded model, a declared covalent adduct. Those are
bonds molechestra was told about or detected by distance, each with a limit of its
own (`--ss-cutoff` 2.5 Å for a disulfide, 3.0 Å for a metal), so their length is
something you decided and `validate` reports it instead of overruling it. The
abort is for the peptide bond of the chain and for everything inside a residue,
which is the geometry the preparation itself produced.

Separately, a peptide bond more than **5 σ** from its crystallographic
value (Engh & Huber; the line at which the wwPDB validation report flags one for
inspection) is reported as a warning — it catches the softer junctions, around
1.42 Å, that the energy rule lets through. Everything measured goes to
`validation.json`, as `strained_bonds` and inside `geometry` as `peptide`.

The length of the peptide bond is measured **twice**, with the same numbers in
both places. The second one is earlier: when `--on-gaps model` rebuilds a loop,
the QC that accepts or rejects each attempt (§7.4) now also looks at the
junction bonds. A bond strained by 10 kcal/mol means the minimisation did not
close the junction and the model is thrown away; one that is merely beyond 5 σ
is written into `modeled_loops.qc` and the model is kept.

> What is modelled is a **model**, not experimental data. molechestra warns about it,
> records it in `state.json` and it has to be declared in methods. Look at it
> before trusting it.

It needs **PDBFixer** (`conda install -c conda-forge pdbfixer`, already in
`environment.yml`). If it is missing, the error says how to install it and what
the alternative is.

### 7.4.1 Modified amino acids in the chain

Many enzymes carry a residue that is not one of the 20: the **Lys-PLP** of a
transaminase, the **MIO** of an ammonia lyase, the **carbamylated Lys** of a
class D β-lactamase, the **oxidised Cys** of a nitrile hydratase, a
phosphoserine. In the PDB they all come as `HETATM`, just like a ligand.

Discarding them would leave a hole in the chain right at the active site (in a
transaminase you would lose the catalytic Lys along with the PLP), so **a
modified residue of the chain is never discarded silently**.

#### What it does with each one

They are detected in three ways (one is enough): the mmCIF declaring them
`peptide linking`, them being in the catalogue, or them having a real peptide
bond with a neighbour. Then, depending on the residue:

| Policy | What it does | Examples |
|---|---|---|
| **amber** | loads the published parameters AmberTools already ships | SEP, TPO, PTR, phospho-His, ALY, HYP, GFP chromophores |
| **convert** | takes it back to the parent amino acid because the modification is an artefact of the method | MSE → MET (the Se is from phasing) |
| **revert** | the same, for crystallisation artefacts | CME (β-mercaptoethanol), CSX |
| **parameterise** | there are no published parameters: it computes and stores them | LLP, KCX, MIO, TPQ, CSO, CSD, FGL… |
| **manual** | molechestra cannot do it on its own, and aborts explaining | SEC (GAFF2 has no selenium) |

The complete catalogue (32 residues), with the enzymes each one appears in,
their protonation states and the literature for each:

```bash
molechestra params --modres
```

#### How one gets parameterised

It is AMBER's standard recipe for a non-standard residue:

1. the residue is taken **from the crystal** and given ACE/NME caps built from
   the atoms of the real neighbours, so that the geometry of the junction is not
   invented;
2. the chemistry comes from the mmCIF's `_chem_comp_bond` and from the
   **protonation state** the catalogue gives (the literature is there);
3. `antechamber` with GAFF2/ABCG2 on the capped molecule;
4. **the backbone moves to ff14SB**: N, H, CA, HA, C, O take the types and
   charges of the parent amino acid, read from AmberTools' `.lib`. That way the
   residue's phi/psi uses the same torsions as the rest of the protein;
5. `parmchk2` fills in what is missing **and is filtered**;
6. `tleap` builds the `.lib` with head and tail, and it is stored in the
   library.

> **Why the filter in step 5 is not a detail.** `parmchk2` also writes the pure
> ff14SB terms (C–N, C–CX–N…) with GAFF2 values. A `frcmod` like that, loaded
> after ff14SB, **redefines the peptide bond of the whole protein** and nothing
> fails: C–N would go from 490 kcal/mol and 1.335 Å to 317 and 1.397 Å. molechestra
> keeps only the terms that have at least one GAFF type.

#### Protonation states

The PLP one depends on the enzyme's fold, so it is a decision, not a datum. The
default is the one **seen by neutrons** in aspartate aminotransferase (N1
protonated, neutral Schiff base, phenolate; charge −2):

```bash
molechestra all ... --modres-variant LLP=tipo-II     # tryptophan synthase and similar
molechestra all ... --res-state A:338=S1P            # monoanionic phosphoserine
```

#### When it digs its heels in

- **Incomplete residue**: if the FGL of a sulfatase is missing the CB and both
  oxygens, half a molecule cannot be parameterised, and it says so with the list
  of missing atoms.
- **No `_chem_comp_bond`**: if you fed it a `.pdb` instead of the RCSB `.cif`,
  there is nowhere to get the chemistry from.

In both cases the way out is `--modres-revert`, which takes it back to the
parent amino acid — it changes the chemistry, which is why it has to be
requested explicitly.

#### Correcting the torsions by hand

`parmchk2` estimates by analogy what it cannot find, and warns when the analogy
is weak (a high penalty). If you want to replace those terms with a QM scan of
your own:

```bash
molechestra all ... --modres-frcmod LLP=my_torsions.frcmod
```

It is loaded **after** molechestra's, so its terms win.

#### They already come parameterised

molechestra ships **8 already solved residues** (`LLP`, `KCX`, `MDO`, `CSO`, `CSD`,
`TPQ` and two covalent adducts). A system with Lys-PLP is prepared in **0.6 s**
instead of waiting for `antechamber`. It happens on its own; they are listed by
`molechestra params --list`.

They are not literature parameters: molechestra computed them. The recipe, the
provenance and **which published alternatives exist** are in
`molechestra/cofactors/published/residues/README.md`. For `LLP` there is a published
set of higher quality (Chen 2022, HF/6-31G\*, four PLP states), which comes in
Xplor/NAMD format and would have to be converted.

#### Precision levels: the best available, and the one below as a net

Every library entry has a **level**, and `param` uses **the most precise one it
finds stored**:

| level | what it is | how long it takes |
|---|---|---|
| `resp` | two-stage RESP on the **HF/6-31G(d)** ESP: the level ff14SB was fitted at | minutes to hours |
| `abcg2` | AM1-BCC/ABCG2 on GAFF2 — the **fallback** | seconds |

You do not have to ask for anything. **RESP is the default** for everything
molechestra parameterises (modified residues, and also the ligand and the cofactor:
see §7.4.2). If nothing is stored at the `resp` level, it is computed; with
`--am1bcc` it stays on the fallback.

Psi4 lives in a separate environment created by `molechestra install` (or by hand,
once):

```bash
conda create -y -n molechestra-qm -c conda-forge psi4
```

If Psi4 is missing, if the SCF does not converge or if the fit fails, **the
preparation is not aborted**: the fallback charges are kept, the system is
stored with its real level and a warning is issued. That is the net.
`molechestra doctor` says in one line whether RESP is available.

There is a net the other way round too: if what does not converge is
antechamber's **AM1** (`sqm`, which happens with the NADP⁺ of some crystals) and
the requested charges are RESP, molechestra does not throw the run away. From
antechamber it only needs the **GAFF2 types and the connectivity**, because RESP
replaces every charge: it retries with `-c gas` (Gasteiger, no QM), warns, and
if RESP then fails it **aborts** (Gasteiger charges are not a charge model for
MD). If the requested level was AM1-BCC/ABCG2 there is nothing to save and it
aborts straight away, saying that changing charge model is no way out: BCC and
ABCG2 use the same AM1.

Two things worth knowing about the RESP:

- the default geometry is **the crystal's** (`--resp-geometry none`). This is
  not laziness: on ACE-ALA-NME, optimising in vacuum worsens the agreement with
  ff14SB from 0.049 to 0.111 e, because the isolated dipeptide folds onto
  itself. With `--resp-geometry full` it is optimised anyway;
- of the backbone, **N, H, C and O** are fixed, not CA/HA, and they enter as a
  **restraint of the fit** instead of being overwritten afterwards. That is why
  a RESP residue has `correccion_carga = 0`.

The details, the measurements and the declared limits are in PROJECT.md §5.18.

### 7.4.2 Ligand and cofactor charges: RESP by default

The ligand (the `--smiles`) and the cofactor that molechestra parameterises on its
own (when there are no published parameters and none come from the command
line) carry **RESP HF/6-31G(d) charges**, the same level the ff14SB charges were
derived at:

1. `antechamber` runs as usual with ABCG2: it assigns the **GAFF2 types** and
   leaves the fallback charges;
2. Psi4 computes the HF/6-31G(d) electrostatic potential on a
   Merz-Singh-Kollman grid, and AmberTools' `respgen`/`resp` do the two-stage
   fit, **without restraints** (only the total charge);
3. the RESP charges replace the ABCG2 ones and only then do `parmchk2` and
   `tleap` run.

| | RESP (default) | `--am1bcc` |
|---|---|---|
| ~20-atom ligand | 15–45 s | seconds |
| 50–110-atom cofactor | 4–30 min (once only: it stays in the library) | seconds–minutes |
| needs | the `molechestra-qm` env with Psi4 | nothing extra |

- **Geometry**: the input one (`--resp-geometry none`): the crystal's for the
  cofactor, RDKit/MMFF's for the ligand. `full` optimises at HF/6-31G(d) first,
  9 times slower and with the risk of folding charged molecules.
- **Library**: RESP and AM1-BCC are stored under different keys
  (`...-gaff2-resp` / `...-gaff2-abcg2`) and coexist. Anything already
  parameterised with AM1-BCC is recomputed with RESP the first time it is used
  (if Psi4 is available).
- **Without Psi4** the fallback is used, with a warning issued once. To
  deliberately skip the RESP: `--am1bcc` (and `--charge-model bcc` for classic
  AM1-BCC instead of ABCG2).
- The methods paragraph (`molechestra methods`) declares the level that was
  **actually** used, with its citations.

### 7.4.3 Covalently bound cofactors

In many oxidases the flavin is not simply lodged in the site: it is **bound by a
covalent bond** to a residue. The typical cases:

- **8α-histidyl-FAD** — vanillyl alcohol oxidase, MAO-B, cholesterol oxidase;
- **8α-cysteinyl-FAD** — mammalian MAO A and B (careful: the fungal MAO-N of
  3ZDN is **not** covalent);
- **6-S-cysteinyl-FAD** — trimethylamine dehydrogenase;
- **bicovalent** (both at once) — berberine bridge enzyme;
- **lipoyl-Lys** and **biotinyl-Lys** — pyruvate dehydrogenase, carboxylases.

Treating them as a loose cofactor is a big physical error: the cofactor can
float away during the MD, and the residue is left with a hydrogen it does not
actually have.

```bash
molechestra params --covalent          # the catalogue of known linkages
```

#### It is detected on its own, and from the mmCIF

molechestra reads the mmCIF's `_struct_conn` block, which is where the depositor
declares the covalent bonds. **Never from the geometry**: a short contact is not
a bond, and confusing the two would create an invented bond.

```
separate: the cofactor is COVALENTLY bound to the chain:
          FAD600(A) - HIS422@NE2 -> FHI
separate: adduct FAD600(A) - HIS422@NE2 -> residue FHI A:422 with 63 heavy
          atoms (10 from the residue + 53 from the cofactor)
```

#### Why a single unit and not two

A covalent bond between two tleap units can be made in two ways:

1. **Two units plus `bond`**, like disulfide bridges. The problem is that the
   parameters of the crossing — the bond, the angles and the dihedrals that go
   through it — do not exist anywhere, and `parmchk2` **cannot generate them**
   because it never sees the two molecules together. They would have to be
   written by hand.
2. **A single unit** containing the residue and the cofactor. The crossing is
   *inside* the molecule, so the charges are computed on the real species and
   `parmchk2` generates the crossing parameters like those of any other bond.

molechestra does the second. Measured on 1VAO, the crossing comes out with its bond
(`na–c3`, 1.464 Å), **5 angles and 13 dihedrals**, all derived from the
molecule.

Consequences worth keeping in mind:

- the cofactor **stops being a separate molecule**: it is not extracted to
  `cof_<chain>.pdb` and it is not parameterised separately;
- the `analyze` masks are the adduct's: **`FHI@N5`**, not `FAD@N5`;
- the docking box is still centred on the cofactor's reactive atom, which lives
  inside the protein (that happens on its own).

#### The tautomer shifts on its own

This is the trap of the case, and it is silent. The His `_chem_comp_bond`
carries **a fixed tautomer**: `ND1=CE1` with the H on NE2. If the cofactor binds
to ND1 — which is what happens in 3D2H — that nitrogen ends up with four bonds
and the valence rules read it as an **imidazolium (+1)**: the adduct would end
up with charge **−1 instead of −2**, without anything failing.

The real chemistry is that when a nitrogen of the imidazole is substituted the
tautomer shifts: the double bond moves to the other side and the H of the other
nitrogen leaves. molechestra does that and says so:

```
covalent: binding ND1 shifted the tautomer: the ND1=CE1 double bond moves to
          CE1=NE2 (so the N-substituted ring stays NEUTRAL, which is the real species)
```

It holds for any N=C–N amidine motif: histidine, adenine, the guanidine of an
Arg.

#### The charges are computed on the crystal geometry

For a large adduct (90 atoms and up) molechestra does **not** optimise the geometry
in the gas phase before computing the charges:

```
param: FHI has 111 atoms: the charges are computed on the CRYSTAL GEOMETRY
       (sqm maxcyc=0), not at a gas-phase minimum that would fold the phosphates
       onto the molecule
```

The reason is physical: in vacuum the two FAD phosphates fold onto the rest of
the molecule looking for hydrogen bonds that do not exist in the protein, and
the charges come out of that artificial conformation. Measured on the 1VAO
adduct, the optimisation went down by **31 kcal/mol** — that is the folding —
and was still running after 45 minutes; the single point takes **4 seconds**. It
is changed with `--modres-sqm-maxcyc`.

#### Bicovalent

If the cofactor is bound to **two** residues (in 3D2H, the FAD to His104 through
the 8α and to Cys166 through C6), molechestra models **both bonds**, with no flags:

- the cofactor is fused with **one** of the residues into the `FBC` unit;
- the **other** residue stays as another unit of the chain (the first two
  letters plus `F`: `CYF` for a Cys, `HIF` for a His) and tleap joins it to
  `FBC` with a `bond`, just like a disulfide;
- the charges and the crossing parameters come from **one** molecule containing
  both capped and joined pieces: parmchk2 and the RESP see both bonds. The
  backbone of both residues stays in ff14SB and each unit comes out with an
  integer charge (in 3D2H, `FBC` −2 and `CYF` 0).

**Which residue stays separate.** By default, the Cys. With
`--covalent-fuse CHAIN:NUM` you choose the one that is fused with the cofactor
and the other one stays separate. The separate residue has to be in this table,
which says which ff14SB backbone describes it once the bond replaces its H:

| separate residue, bound through | ff14SB backbone | charge |
|---|---|---|
| Cys `SG` | `CYX` (thioether) | 0 |
| His `ND1` | `HID` (the substituent where HID carries the H; the NE2 is left pyridine-like) | 0 |

Both are verified on 3D2H (the Cys separate, and the His separate with
`--covalent-fuse A:166`): charge −2 and the same types and crossing parameters
in both partitions. **Careful:** the charges near the bond that is cut depend on
the partition. With RESP (the default), in 3D2H the C8M goes from +0.23 (Cys
separate) to −0.60 (His separate); both give units with integer charge and a
stable geometry, but not the same local electrostatics, and the His-separate one
is worse: it leaves the C8M hydrogens at +0.41 and those of the His CB at +0.55,
artefacts of the integer-charge restraint. Use the default unless you have a
reason. If `--covalent-fuse` changes the partition, `separate` says so and
`molechestra methods` adds the sentence that declares it. With another separate
residue (a His bound through `NE2`, which has no real structure behind it, or
Tyr, Ser, Asp, Lys…) molechestra aborts in `separate` and tells you whether the other
partition would do; in the PDB there is no metal-free cofactor bound that way (a
survey of 2026-11-12: every bicovalent flavin is 8α-N1-His + 6-S-Cys, and the
double bilins, Cys + Cys).

If the cofactor C that receives the bond is aromatic (the C6 of the flavin),
GAFF2 does not carry its improper (`ca-ca-ca-ss`) and parmchk2 puts the generic
10.5 kcal/mol one; molechestra replaces it with that of aromatic substituents from
`gaff2.dat` (`ca-ca-ca-c3`, 1.1), read from the file, on any cofactor–protein
bond, including a monocovalent 6-S-cysteinyl.

The `analyze` masks are those of the units: `FBC@N5`, `CYF@SG` (or `HIF@ND1`).
`--covalent-link`, which modelled only one of the two bonds, aborts on a
bicovalent one: it left the other at bonding distance without a bond.

#### Bilins (PEB, PUB, DBV)

The bilins of the phycobiliproteins hang from the chain by a thioether between
the `SG` of a Cys and the exocyclic C3′ of ring A (atom `CAA`), and the ones of
the phycoerythrins carry a **second** one on the C18′ of ring D (atom `CAD`).
molechestra handles them like any other adduct, with three differences that are
theirs alone:

- **the bond is an addition, not a substitution.** The thiol adds across the
  C=C of the side chain, which is left saturated. The CCD describes the **free**
  chromophore, so for PEB and DBV it carries `CAD=CBD` double (and DBV also
  `CAA=CBA`); without the rule the side chain came out as a vinyl sulfide, sp²
  and with **two hydrogens fewer**, and nothing failed, because the formal
  charge does not change. The rule is declared per catalogue entry, because on
  an aromatic carbon (the C6 of a flavin) the same bond **substitutes** instead.
- **which Cys is fused is fixed**: the one of ring A, the canonical attachment
  and the only one a singly linked bilin has. Both bonds are Cys–SG, so without
  the rule the order of the `_struct_conn` decided, and with RESP the partition
  is worth up to 0.8 e near the bond that is cut. The unit of a doubly linked
  bilin is `BBC` (`FBC` is the flavin one) and the Cys of ring D stays as `CYF`.
- **the protonation state of the chromophore is not in the crystal.**

```
--bilin-state protonated   # default: four N-H, cationic core, adduct -1
--bilin-state neutral      # the free base the CCD describes, adduct -2
```

Unlike `--heme-state` and `--fes-state`, which abort when they are missing,
this one has a **default with a source**: for the bilins of the cryptophyte
antennae the computed pKa in the protein are **> 8** when the chromophore pairs
with a Glu or an Asp — which is where the doubly linked ones are — and **> 7**
when it does not, validated against absorption spectra measured from pH 4.0 to
9.4, and the conclusion is a "preferential population of the fully protonated
state … regardless of the specific type of pigment and local protein
environment" (Corbella et al., *Phys Chem Chem Phys* 20 (2018) 21404,
doi:10.1039/c8cp02541j). Two caveats worth carrying: the pH range they analyse
is that of the lumen, "pH ~5-7", not the 7.4 molechestra protonates the protein at;
and for a bilin with no anionic partner the same authors say "some minor
fraction of these pigments could be present in their deprotonated form", so the
default is the majority species there but less firm. "Fully protonated"
means the **four** pyrrole nitrogens with an H and a cationic core: four N–H
resonances by NMR in Rockwell et al., *Biochemistry* 54 (2015) 2581
(doi:10.1021/bi501548t), with "fully protonated" measured directly on a bilin
held by two thioethers in Ulijasz et al., *J Biol Chem* 284 (2009) 29757
(doi:10.1074/jbc.M109.038513) as **secondary** support — that one's second
thioether is on the C10 of the methine bridge and is photolabile (Burgie et al.,
*Structure* 21 (2013) 88, doi:10.1016/j.str.2012.11.001), so it is not the same
architecture. With the two ionised propionates the adduct comes out at **−1**.
molechestra says on the console which species it is using and `molechestra methods` writes
it down with its reference.

`neutral` is the tautomer the dictionary itself carries (PEB deprotonated at
`NB`, PUB and DBV at `NC`); molechestra does not move it to another ring.

Only PEB, PUB and DBV are in the catalogue. CYC and BLA name the **propionate**
methylenes `CAA`/`CAD`, so the same entry would put the bond on the wrong atom;
M1V uses the same naming as PEB/PUB/DBV and stays out only because no structure
was checked.

A cofactor bound through a linkage molechestra does **not** know is still handled —
the chemistry comes from the dictionary — with one exception: if the bond lands
on a carbon carrying an isolated, non-aromatic **C=C**, `param` (and `protonate`,
which builds the same molecule for the docking receptor) aborts. There the bond
is an addition and the side chain has to be saturated, which cannot be deduced,
and the species would otherwise come out sp² with two hydrogens missing and the
same formal charge, so nothing else would catch it. The real case is biliverdin
(`BLA`, vinyls `CAB=CBB` and `CAC=CBC`) in the bacteriophytochromes. A double
bond to an O or an N does not trigger it: on a carbonyl or an imine the bond
substitutes instead of adding.

One thing to know before running a whole phycobiliprotein: two **different**
bilins bound through the same linkage would be the same unit (in PE545, 1XG0,
the α subunits carry DBV and the β ones PEB, both through `CAA`). They are
different molecules, so `separate` aborts and asks for `--chains` or
`--no-covalent`.

### 7.5 Two things molechestra looks at in your SMILES

The ligand always comes in through `--smiles` and **molechestra never changes it**:
the reactive species is your choice. But there are two mistakes that used to be
expensive to discover late.

**Protonation.** The ionisable groups of the SMILES (carboxylic, sulfonic and
phosphonic acids, phosphoric acid and its monoesters, aliphatic amines,
guanidines) are
checked at the pH of the run (`--ph`, 7.4 by default). Each group carries the
pKa of a model compound with its source (acetic acid 4.76, methylamine 10.62,
guanidine 13.6, ...) and the populations come from Henderson-Hasselbalch. If
the form you wrote is not the predominant one, you get the form that is, in
either direction (a neutral amine at pH 7.4, but also a carboxylate at pH 2):

```
ligprep: ionisable groups of the SMILES checked at pH 7.4 (typical pKa of a
model compound per group, Henderson-Hasselbalch; ...):
    - un-ionised carboxylic acid: at pH 7.4 it is mostly the carboxylate:
      C(=O)[O-] (99.8 %; the form you wrote, 0.2 %) [model: acetic acid,
      pKa 4.76 (...)]
  Formal charge of the SMILES you passed: +0. ...
```

If the pKa is within 1 unit of the pH, both forms are populated (the minor one
is at least 9 %): the message gives both percentages and no correction. It is
not a pKa predictor: substituents can move the pKa of your ligand by several
units, and each site is judged on its own (in a diamine or a diacid the sites
shift each other). It does not check amides, anilines, sulfonamides, acyl- or
sulfonylguanidines, sulfate esters or phosphate diesters. To silence it:
`--no-check-protonation`.

**Stereochemistry.** After generating the 3D geometry it is compared with the
SMILES:

- If there is an **unspecified** chiral centre, ETKDG picks one. That is
  reproducible (fixed seed) but arbitrary, and you are told which one it picked.
  With a chiral substrate you have to write the configuration (`@` / `@@`) or
  you end up simulating whichever enantiomer came up.
- If there is a **specified** centre that the 3D structure does not respect,
  that is a **hard error**: it would mean simulating a different molecule.

---

### 7.6 Before spending GPU time: which pose do I start from?

#### How many distinct binding modes there are

```bash
molechestra modes -o systems/X
```

Vina returns 20 poses, but those are not 20 binding modes: very often they are
the same pose moved by half an ångström. `modes` groups them by RMSD and tells
you how many there really are, which one to seed each with, and writes a
`run_modes.sh` with one system per mode.

The RMSD is computed **with symmetry** (a phenyl rotated by 180° is the same
pose) and **without superposing** (the poses are already in the receptor's
frame; aligning them first would measure the shape of the molecule, not where it
is).

Within each mode the seed is the pose with the **best reactive geometry**, not
the best score: Vina's score knows nothing about your reaction.

##### Measured on 3ZDN

| | poses | modes | best score | best geometry |
|---|---|---|---|---|
| RR | 16 | **12** | mode 1, 4.81 Å | mode 2, **3.24 Å** |
| SS | 15 | **10** | mode 1, 4.30 Å | mode 3, **3.50 Å** |

In both cases the best-scoring mode is **not** the one with the best geometry,
and the score difference between them is within Vina's error. The ranking does
not distinguish which the productive mode is.

This is what you have to look at before running more replicas: if all three
start from the same pose, the spread you measure is the thermostat's, not the
binding mode's. With `run_modes.sh` you prepare one system per mode and then
compare the %NAC between them with the error bars of §8. If one separates, that
is a prediction; if they all overlap, the conclusion is that this level of
theory does not distinguish the productive mode — and that is a result too.

`--top-modes N` changes how many go into the script (3 by default, one per
replica). If a mode with better geometry is left out on score, you are warned.

#### Does the docking reproduce a pose that is already known?

```bash
molechestra redock -o systems/X --redock-resname LIG     # the co-crystallised one
molechestra redock -o systems/X --redock-ref pose.sdf    # an external reference
```

Below 2 Å it counts as a hit.

**It is a weak test, and it is worth being clear about that before looking at
the number.** It is *self-docking*: the box is centred on the ligand being
searched for, the protein is in the conformation it adopted with that ligand
inside, and the ligand is the same one. Getting it right means the search finds
a pose that was practically handed to it. **Getting it wrong, on the other hand,
is informative**: if the protocol cannot re-find the known answer, there is no
reason to believe it about the unknown one.

There is a third outcome, reported separately: the protocol **finding** the
correct pose but **not ranking it first**. Searching well and scoring well are
two different things, and in that case choosing the pose by affinity would mean
choosing the wrong one.

Before measuring, `redock` compares the **stereochemistry** of the docked ligand
(the `--smiles` one) with the reference's (taken from its coordinates), through
the InChI `/b`, `/t` and `/m` layers. If they are different stereoisomers it
says so and records it in `redock.json` (`estereo_coincide: false`): no pose can
match, and the RMSD does not measure the protocol. It happens with SMILES taken
from the CCD: in the Astex set, 1GPK (huperzine A) and 1OF6 carry the enantiomer
of the crystal ligand.

### 7.7 Accelerated sampling: GaMD

```bash
molechestra md-inputs -o systems/X --gamd
```

It writes `gamd.in` **alongside** `md.in` (not in its place: a conventional run
and a GaMD run answer different questions) plus a `GAMD_README.md`. GaMD is run
by hand, one replica at a time, with **`gamd.repN.in`**: each one carries its
own `ig` (the rule of the production chunks, with `k` = the last production
chunk + 1, raised past any `ig` of heat, the eq stages or the chunks; recorded in
`state.json` as `gamd.seeds`; a GaMD run already done in the work dir keeps its
`ig` when you regenerate, and production avoids it). `gamd.in` is only the template: its
`ig=IG_PLACEHOLDER` is not a number (sander 26 aborts on such a line with
"error in reading namelist cntrl"). The README has the command for each replica.

**The one thing you need to know before using it: the GaMD trajectory is NOT in
the Boltzmann ensemble.** Any population you measure on it — the %NAC included
— is biased. It has to be **reweighted** with the boost recorded in
`gamd.log`, and that is what `analyze --gamd` does:

```bash
molechestra analyze -o systems/X --gamd --reactive-pair 'NDP@C4N:LIG@C1'
```

What it does:
- Analyses `rep*/gamd.nc` and starts at the **first production frame**: the cMD
  and the boost equilibration are not measured.
- Matches each frame with its ΔV from `gamd.log`, by step number, respecting
  `--stride`.
- Reweights with the **second-order cumulant expansion** (Miao et al. 2014, the
  same as PyReweighting). It gives the **reweighted %NAC** of each pair and
  replica, with its between-replica interval, the **PMF along the reactive
  distance** and the **PC1–PC2 PMF** (`data/gamd_pmf_*.dat`).
- Reports the **ΔV diagnosis** (standard deviation, skewness, anharmonicity).
  With σ(ΔV) > 10 kT the expansion stops being reliable and it says so.
- `SUMMARY.md` opens with that section and warns that the tables below (RMSD,
  raw %NAC, clusters) describe the **biased** trajectory.

Without reweighting, the data are good for seeing **which** transitions occur,
not **how long** the system spends in each state.

The run has three stages and the order is not negotiable: conventional MD to
gather the energy statistics (`--gamd-cmd-ns`, 2 by default), boost
equilibration that is **not measured** (`--gamd-eq-ns`, 8 by default), and
production with the boost fixed. `--igamd` chooses what it is applied to (1
dihedral, 2 total, 3 both, which is the default and the most used in
protein–ligand work).

### 7.8 Predicted structures (AlphaFold, ESMFold)

In an AlphaFold PDB the B-factor column **is not a B-factor: it is the pLDDT**
(0–100, higher is better). Numerically it looks the same, so nothing fails;
anything that interprets B-factors is simply reading something else.

`separate` detects it on its own and reports the distribution:

```
>= 90   very high     side chain reliable
70-90   high          the backbone is fine
50-70   low           the backbone is doubtful
< 50    very low      probably disordered; do NOT interpret
```

and names the worst residues. An MD run over a region with pLDDT < 50 measures
the fluctuation of something the predictor could not model: check whether they
fall near the active site before interpreting RMSF or loop motions.

```bash
molechestra all --structure af_model.pdb --trim-plddt 50 ...
```

trims **the tails only** below that threshold. A low-confidence stretch in the
middle of a chain is left alone: removing it would split the protein in two,
which is the same decision a crystallographic gap poses (`--on-gaps`). The
original is kept as `full.pdb.pre-trim`.

---

## 8. Analysing the dynamics

Once the replicas have finished, `molechestra analyze` computes everything that is
usually needed. **It goes outside `molechestra all`**: it is not a preparation
stage, it is run on a system that has already been simulated.

```bash
molechestra analyze -o systems/3ZDN_RR
```

That is all: it finds the `.prmtop`, the `rep*/md.nc` trajectories, the ligand
and cofactor residue names, and **the reactive atoms the system was prepared
with** (it reads them from `state.json`), and does the seven analyses.

### First of all: was the ligand still in the site when production started?

Before any analysis, `analyze` answers the question the rest of the report
depends on. The equilibration can move a ligand out of the pocket — that is
what `--unrestrained-ligand` makes possible. That a free molecule moves a long
way while everything else is held is measured here: in the 1CA2 control of
F383 an unrestrained water went **from 2.087 Å to 6.4 / 4.3 / 3.07 Å** from the
Zn during the second equilibration stage, in all three replicas, with the
solute still restrained at 2 kcal/mol Å². Two honest caveats about that
precedent: losing a metal's coordination is **not** the same as leaving the
site, and this check would not have measured it anyway — a kept crystal water
is `WAT`, which molechestra refuses as a ligand resname and which cpptraj leaves
out of the masks this measurement is built on. It is the reason to look, not
an example of what the check catches. What it does catch was measured on 7B7G
(three replicas of 2 ns): with the fragment B11 left unrestrained, the check
marked it as having left during the equilibration in 1 of 3 replicas, and in
0 of 3 with B11 restrained. A ligand that left before production means the
production you ran is not of the complex you prepared.

**What is compared.** The contacts each ligand has in the **starting geometry**
(the `.inpcrd`) against the ones it still has in the **last `.rst` of the
equilibration**, which is the structure production starts from. A contact is
the one the `contacts` analysis already defines: cpptraj's `nativecontacts`
between heavy atoms below 4.5 Å, ligand against protein (+ cofactor), with the
native set taken from the reference.

**The criterion is contacts, not a distance.** A ligand is marked as having
**left** when it keeps **≤ 10 %** of the residues it was in contact with at
the start. That 10 % is a decision of this project (2026-11-28: "when
it breaks 90 % of the contacts with the residues we take it to have
separated"); it has **no bibliographic source** and none is claimed. It is
registered in `molechestra/defaults.py` like every other threshold, and it travels
inside the result, so the verdict can be re-derived.

**Read "≤ 10 %" as "almost nothing left".** Residues are counted whole, so
with the N of a real pocket the criterion is much stricter than the number
sounds: in the 5G6R run the `contacts` analysis found **10** residues around
the ligand, and with N = 10 "left" means *at most one residue still in
contact*; with N < 10 it means *none*. Very few false alarms, and the dominant
failure mode is the opposite one — a ligand that slid into a neighbouring site
and kept two or three residues is reported as having stayed.

**This check marks, it does not stop.** Nothing is aborted and nothing is
re-run: stopping would break chained queues. The one exception is the ligand
you asked for with `--unrestrained-ligand`: for that one `run_replicas.sh`
runs the same measurement before each production and stops it (the site gate,
below). The verdict is left where it gets read:

- **`site_check.json`**, next to the run, with the criterion, the per-replica
  and per-ligand counts and the `.rst` each one was measured on. The cpptraj
  inputs and logs stay in `site_check/`, so the measurement can be repeated by
  hand.
- **at the top of `SUMMARY.md`** and of the HTML report, above every other
  section, and in `summary.json` under `site_check`.

It runs **for every ligand** of the system, not only for one left
unrestrained: a restrained ligand that left is worse news, not better. With
`--n-lig-copies` each **copy** gets its own verdict and its own row, because
three copies that stayed must not cover for one that left. And it **always
speaks**: if every ligand stayed, the report says so too; if it could not be
measured (no `.inpcrd`, an equilibration that has not reached its last stage,
cpptraj failing), it says that, with the reason, replica by replica — "not
checked" is never silent and never reads as "it stayed". On a system built
with `--no-ligand` it simply says the check does not apply.

**Two limits worth knowing.** The environment is protein + cofactor, the same
as in `contacts`: a crystal metal or het group that is not part of a bonded
model does **not** count as a contact, so a ligand held only by a metal can be
marked as having left. And the `.rst` of the last equilibration stage is
rewritten by the engine every `ntwr` steps while that stage runs, so when the
run has not reached production the report says the file may be an intermediate
snapshot instead of pretending otherwise.

**Without waiting for the production.** The same check is a subcommand of its
own, so the verdict can exist as soon as the equilibration ends:

```bash
molechestra site-check -o systems/3ZDN_RR
```

#### The site gate (`--unrestrained-ligand`)

When a ligand is left out of the positional restraints with
`--unrestrained-ligand`, `run_replicas.sh` does not leave this to be read
afterwards. Between the last equilibration stage of each replica and its
production it measures that ligand with **the same criterion and the same
threshold** as the check above (the same cpptraj input, the same ≤ 10 % of
the starting residues, read from `molechestra/defaults.py` when it measures):

- the ligand **stayed** (every copy): the production starts;
- it **left**, or its position **could not be measured** (cpptraj failed,
  `python3` could not import molechestra, the resname is not in the prmtop): the
  production of **that replica is not run**. A gate that could not measure is
  not a pass.

The other replicas carry on. At the end the script exits with **17** and lists
the replicas it stopped (`molechestra run` turns that into an error that says so).
The log says what was measured (residues in contact at the start and at the
end, per copy), the value, the threshold, its source and what to do; each
`rep*/site_gate.json` keeps the verdict and the sha256 of the `.rst` it was
measured on.

It measures again **on every launch**, also when the equilibration stages are
skipped because they are already done: a stopped replica is stopped again on a
relaunch. The only case it does not measure is a production in chunks that
has **already started** (some `md.NNN.rst` on disk, run before the gate or
with `SKIP_SITE_GATE=1`): the gate sits before the production, and cutting
one halfway would leave a replica of another length; the log says so, and
the site check still marks it. A copy of the ligand with no contact at all in
the starting geometry cannot be judged, and stops the replica like a failed
measurement. `molechestra continue` refuses
to extend a replica the gate stopped — from its own `rep*/` or with
`--rst rep*/eqN.rst` — while the restart it measured is still the one on disk.

What to do with a stopped replica is your decision. A ligand that leaves when
it is free is a result of that choice, worth writing down. To keep it in the
site, prepare again without `--unrestrained-ligand`. To run the production
anyway, knowing it is not the complex you prepared:

```bash
SKIP_SITE_GATE=1 bash run_replicas.sh systems/7B7G      # this launch only
molechestra md-inputs -o systems/7B7G --unrestrained-ligand B11 --no-site-gate   # always
```

Either one leaves a `WARNING` at the top of the log and `"decision":
"skipped"` in every `rep*/site_gate.json`; `molechestra continue --no-site-gate`
does the same for a stopped replica. The gate needs `python3` able to import
molechestra from the path `md-inputs` wrote into the script (`MOLECHESTRA_ROOT`; set it
in the environment if molechestra lives elsewhere on the machine that runs the MD)
and `cpptraj` on the `PATH`.

### Did the bilayer reach a plateau? (membranes)

On a `--membrane` system `analyze` also checks whether the **xy area of the
box** stopped moving, first on the second half of the bilayer equilibration
stage (the unrestrained NPT stage `md-inputs` adds, see §6.6) and then on the
whole production. The criterion is the published one (LiveCoMS best practices
for lipid membranes, Smith, Klauda & Sodt 2019: "track surface area per lipid
as a function of time and verify that this has reached equilibrium via block
averages and autocorrelation analysis", after Venable, Brown & Pastor 2015).
**No numerical threshold of drift is published**, so the decision rule is
molechestra's own and is declared as such: the window is split in two halves, the
noise around the linear trend and its integrated autocorrelation time give the
error of the difference of the two means, and

| Verdict | When |
|---|---|
| `plateau` | the halves differ by less than the 95 % two-sided Student quantile (at least 2) times that error, and each half holds at least 10 independent samples |
| `drift` | they differ by more |
| `undetermined` | they agree, but the window is too short for its correlation time |

Measured on synthetic series (ANALISIS F567): it never called the drift of
the F546 run (−1.7 %/ns) a plateau, and it calls a stationary series "drift"
in 6-18 % of the windows (6 % or more even with weakly correlated frames); it
errs on the side of the warning. With several windows (replicas × 2) one false
alarm is likely, so the report says how many windows drift and gives the slope:
one drifting window among several is not proof on its own. The equilibration
window (second half of 5 ns, 125 frames every 20 ps) can only give `plateau`
if the integrated correlation time of the area is short (about 60 ps or less);
with a longer one it says `undetermined`.

It marks, it does not stop: a `WARNING` in the log, the block "Bilayer area:
plateau check" at the top of `SUMMARY.md` (with the slope in Å²/ns and %/ns,
and the area per molecule of each leaflet), `summary.json` under
`bilayer_area`, and the series for plotting in
`analysis/data/bilayer_area_rep*_<stage>.dat` and `..._production.dat`
(time, xy area, area per molecule of each leaflet). The lipids per leaflet are
counted on the restart of the stage: the P31 of each phospholipid head and the
O1 of each cholesterol, by the sign of *z* relative to the centre of the
bilayer. The area per molecule is box xy / molecules, so it includes the
cross-section of the protein. Both leaflets share the xy of the box, so the
area per molecule of a leaflet carries no information of its own, and a
plateau of the total area does not rule out a differential stress between the
leaflets of an asymmetric bilayer. Heads that `lipid21.lib` does not list
(`lipid_ext`, `PH-`) are not counted, and the report says so. Without a
plateau, an area per lipid from that
window is not an equilibrium value: lengthen `--membrane-eq-ns` or discard
that stretch.

Which runs are checked: a system whose `md-inputs` was run with `--membrane`
(with `--membrane-eq-ns 0`, or prepared before the bilayer stage existed, the
last eq stage is checked instead, and the log and the report say so). In a
folder with no `md-inputs` record (a `continue --prmtop/--rst` segment, an
OpenMM or GROMACS export converted to `.nc`, or trajectories from anywhere
with `--prmtop`) the bilayer is recognised from the topology, with the rule
`continue` uses (two or more Lipid21 residue codes: a head plus its tails), and
only the production is checked, with a note that molechestra did not run its
equilibration.

### What it computes

| Analysis | What it gives |
|----------|---------------|
| `rmsd` | RMSD of the **receptor** (backbone, with fitting), of the **ligand** and the **cofactor** (without fitting, in the protein frame), of the whole **complex**, and the radius of gyration |
| `rmsf` | Per-residue fluctuation (CA) with respect to the average structure |
| `pca` | Principal components of the CAs: eigenvalues, % of variance, per-frame projection (the PC1–PC2 landscape is plotted from that) and the modes in NMD format for VMD |
| `cluster` | **Ligand binding modes** (clustering without fitting) with a representative PDB of each cluster |
| `dist` | **Reactive distance**: the pair that defines the reaction coordinate, with the % of the time below the threshold |
| `hbonds` | Ligand↔protein and cofactor↔protein hydrogen bonds. The donors and acceptors are the nitrogens and oxygens **by element** (cpptraj `@/N,O`), not by atom name: a ligand or a cofactor whose parameters name the atoms in any other way (`--cofactor-prep`, `--cofactor-lib`) is measured just the same |
| `contacts` | Residues in contact with the ligand (< 4.5 Å) |
| `natcontacts` | **Native contacts (Q)** within a group of residues or between two. Outside `all`: requested with `--nc-groups` and `--nc-distance` |

### Asking for one, for several, or for all

```bash
molechestra analyze -o systems/X                          # all of them (default)
molechestra analyze -o systems/X --analyses rmsd          # just one
molechestra analyze -o systems/X --analyses rmsd,dist     # as many as you want
```

**They can be chained without paying the cost twice.** The expensive part is
stripping the solvent from the trajectories (95 % of the atoms are water): that
is done **once**, stays in `analysis/rep*_strip.nc`, and the next `analyze`
reuses it. So asking for `rmsd` today and `pca` tomorrow does not re-read the
full `.nc` files. To redo everything from scratch, `--force`.

**A cache is reused only for the source it came from.** Next to each cache
(`strip.prmtop`, `ref_strip.rst`, `rep*_strip.nc`, `site.dat`, the MM/GBSA
topologies and each `mmgbsa/rep*/FINAL_RESULTS_MMPBSA.dat`) there is a
`<file>.source.json` with what it was computed from: path, size and
modification time of each `md.nc` chunk, of the prmtop and of the reference,
plus the options that change it (solvent mask, `--keep-water`, the autoimage
anchor, `--stride`, `--start-frame`/`--stop-frame`, the MM/GBSA parameters).
If anything differs,
for example because the production was re-run in the same folder, that cache
and everything built on it are redone, and the log says which file changed
(`... is not reused: its source changed (rep1/md.nc size ... -> ...)`). Only the
affected replicas are redone. A cache without its `.source.json` (made by an
older molechestra) cannot be checked and is redone too, with a warning.

### Keeping the water: `--keep-water`

By default `analyze` **strips the water and the box ions** before anything
else. That is right for the usual questions (RMSD, RMSF, PCA, binding modes),
it is what every number published from this pipeline so far was measured on,
and it is what makes the cache small: 95 % of the atoms are solvent.

It is not right when **the water is part of the answer**. A water bridging the
donor and the acceptor blocks the hydride transfer; a water completing the
coordination of a metal is part of the site; the solvation shell of a ligand
is what you pay to displace. On a stripped trajectory those questions are not
approximate, they are impossible: `watershell`, `closest`, `radial` against
water, `density`, `volmap`, water-mediated hydrogen bonds, `spam`, `gist` and
`diffusion` have nothing to read.

> **What `--keep-water` does and does not do.** It changes the trajectory in
> `analysis/`, not the analyses. Every analysis molechestra runs today (`rmsd`,
> `rmsf`, `pca`, `cluster`, `dist`, `hbonds`, `contacts`, `natcontacts`) is
> written against explicit solute masks and does not read the solvent, so the
> numbers it prints are the same with and without this flag. What you get is
> `analysis/strip.prmtop` + `analysis/rep*_strip.nc` **with** water, imaged
> and with the frame window already applied, to run the cpptraj analyses
> molechestra does not wrap yet. For example:
>
> ```bash
> cpptraj -p analysis/strip.prmtop <<'EOF'
> trajin analysis/rep1_strip.nc
> watershell :580 lower 3.4 upper 5.0 out shell.dat   # how many waters
> hbond wat :1-577,580 solventdonor :WAT solventacceptor :WAT@O \
>       solvout hb_solute_water.dat bridgeout bridges.dat
> run
> EOF
> ```

```bash
# every water and ion stays (what diffusion or gist need)
molechestra analyze -o systems/X --keep-water all

# the 300 water molecules closest to the solute, frame by frame
molechestra analyze -o systems/X --keep-water 300

# the waters of the site: the 30 closest to the ligand
molechestra analyze -o systems/X --keep-water 30 --keep-water-mask :LIG
```

| | What it keeps | What it costs |
|---|---|---|
| *(default)* | nothing: `strip` of water + box ions | the trajectory shrinks by whatever fraction of the atoms is solvent (in the small test system of F990, 13.4 MB → 202 KB) |
| `--keep-water all` | everything | the cache is **the size of the production** (13.4 MB → 13.4 MB in that same test) |
| `--keep-water N` | the `N` solvent molecules closest to `--keep-water-mask` (cpptraj `closest … first`) | a shell, at the size of a shell (20 waters: 202 KB → 274 KB) |

Two things about `--keep-water N` that have to be said out loud:

* **They are different molecules in each frame.** `closest` keeps the nearest
  `N`, and which ones those are changes as the water exchanges. It is a
  *solvation shell*, not a set of waters you can follow one by one. Which ones
  were kept in each frame is written to `analysis/data/closest_rep*.dat` so
  you can check. To follow a particular water, `--keep-water all`.
* **It renumbers.** The box ions are stripped before `closest` and the
  topology that comes out (`analysis/strip.prmtop`) has only the solute and
  those `N` molecules. If molechestra could not build a name-based mask for the
  ions it aborts instead of renumbering blindly, and tells you to use
  `--keep-water all`.

`--keep-water` is **refused together with MM/GBSA**: GB is an implicit solvent
model, and the kept waters would go into the receptor of `ante-MMPBSA.py`,
counting the solvation twice.

How many waters is "the shell"? cpptraj's own answer is to measure it first:
`watershell` counts how many molecules are within a cutoff of your solute, and
the manual itself says it "is often used prior to the `closest` command in
order to determine how many waters around a solute should be retained".

### Where the imaging is anchored: `--autoimage-anchor`

Every script starts with `autoimage`, which puts the molecules back inside the
box. cpptraj anchors it on **the entire first molecule** by default, and its
manual says that for very densely packed systems that "may not be
appropriate", recommending instead "a small region which should lie near the
center of your system — for example, in a protein dimer system one could
choose a single residue that is near the center of the interface between the
two monomers".

molechestra prepares exactly those systems, so `--autoimage-anchor` defaults to
`auto`:

* **one soluble protein, one molecule** → the bare `autoimage`, which the
  manual calls sufficient "for most cases". Nothing changed.
* **a dimer (or a chain cut by `--on-gaps ter`), or a bilayer** → the anchor is
  **measured**: an extra one-frame pass measures, for every protein residue,
  the distance from the centre of mass of **the protein** (not of the whole
  solute: the lipids of a bilayer would drag it to the middle of the box),
  and anchors on the closest one. The console says which residue and why. It
  is written to `analysis/data/anchor.dat` and reported in `summary.json`.
  If in that frame the protein is not in one piece — the nearest residue
  further from the centre of mass than the protein's own radius of gyration —
  no anchor is chosen, the bare `autoimage` stays and the log says so.

`--autoimage-anchor none` always uses cpptraj's; `--autoimage-anchor :212`
anchors where you say. For condensed systems the manual also mentions
`--autoimage-moveanchor` and `--autoimage-mode byvec`: they are offered and
**not** turned on by default, because the manual says they "may help" and
nobody has measured the two against each other here.

### Which atoms each number is measured on

Until now `@CA,C,N`, `@CA` and "heavy atoms" were written into the code. They
are the defaults still, and now they are flags:

| Flag | Default | Where it goes |
|---|---|---|
| `--fit-mask` | `backbone` = `@CA,C,N` | **every fit**: receptor RMSD, per-chain RMSD, site RMSD, the two passes of the RMSF, the alignment of the PCA and of the clustering |
| `--rmsf-mask` | `ca` = `@CA` | `atomicfluct` (which fluctuation is reported) |
| `--pca-mask` | `ca` = `@CA` | the covariance matrix and the projection |
| `--rmsd-atoms` | `heavy` = `&!@/H` | the RMSD **without fitting**: ligand, cofactor, complex |
| `--contact-atoms` | `heavy` = `&!@/H` | what counts as a contact (`contacts`, `natcontacts`) |

Each takes `ca`, `backbone`, `heavy`, `all` or a cpptraj mask written out
(no blanks in it: `:5&!@/H`, not `:5 & !@/H`, which cpptraj reads as two
masks).

> "Heavy atom" is `!@/H`, selected **by element**. It used to be `!@H=`, which
> is a *name* wildcard — "whose name starts with H" — and therefore also
> dropped a mercury (`HG`), a holmium or a hafnium from the RMSD, the contacts
> and the clustering. For a system without one of those the numbers are
> identical.

**Mass weighting.** The criterion, applied everywhere: **a fit is
mass-weighted, a measurement is not**. Fitting defines a frame of reference
and the physical one is that of the mass distribution; an RMSD without fitting
is a geometric distance and weighting it would make a ligand's RMSD depend on
where its sulfur is. `radgyr` keeps its `mass` because the radius of gyration
is defined with mass.

Before this, four of the six fits (global RMSD, site RMSD, PCA, clustering)
were already mass-weighted and the two passes of the RMSF were not, so **the
only number that moves is the RMSF**: on a 20-residue test system by at most
0.0008 Å (median 0.06 %), and on a real protein it has not been measured.
`--no-fit-mass` turns the weighting off in **all six**, so it is not "the old
behaviour" either: if you are comparing against a number from an earlier run,
say which of the two you used.

> One thing cpptraj makes impossible to separate: `rms … mass` weights **both
> the superposition and the number it reports** — there is only one `mass`
> keyword. So `--fit-mask` does not only change which atoms are superposed, it
> changes what the reported RMSD *is*: `--fit-mask heavy` gives a
> mass-weighted RMSD over the heavy atoms, not the same RMSD measured on more
> atoms. With the default `@CA,C,N` (12.01, 12.01, 14.01) the weighting is
> nearly uniform; with every heavy atom it is not.

### Another reference: the average structure, or the crystal

```bash
# against the average structure of each replica (drift vs fluctuation)
molechestra analyze -o systems/X --analyses rmsd --rmsd-ref average

# the crystal as ONE MORE series, without touching the usual ones
molechestra analyze -o systems/X --analyses rmsd --extra-ref 5G6R.pdb
```

`--rmsd-ref` takes `start` (the default: the structure of `--ref`, i.e. the
starting point of the dynamics), `average`, `first` or `previous`. The average
is cpptraj's documented two-pass idiom (`average crdset` + a second `rms …
ref`), not a keyword of `rms`, and `analyze` writes both passes into the same
`.in` file so you can read what was done.

`--extra-ref FILE` adds the series `bb_xtal` and leaves the rest alone. An
external structure has its **own numbering**: give its topology with
`--extra-ref-parm` (not needed for a PDB or a mol2) and its mask with
`--extra-ref-mask` when it does not match the system's.

### The frame window is over the whole replica

`--start-frame`, `--stop-frame` and `--stride` count over **the replica**, even
when the production came in chunks (`md.001.nc`, `md.002.nc`, … of
`--chunk-ns`). Until now they were applied to each chunk, so `--start-frame
500` on a replica cut into five dropped 500 frames five times. The stride
likewise keeps its phase across the cut.

The window is **baked into the stripped trajectory**: changing it re-strips
(the fingerprint notices) and every analysis afterwards reads that window. If
the frame count of a chunk cannot be read from its NetCDF header, molechestra
warns and falls back to the old per-chunk behaviour rather than guessing.

### Systems without a ligand

In a system built with `--no-ligand` (or with `molechestra analyze --no-ligand` on a
prmtop without `LIG`), whatever measures the ligand is not computed:
`contacts`, `mmgbsa`, `cluster` (except `--cluster-backbone`, which clusters the
backbone), `dist` (except an explicit pair with `--reactive-pair`, e.g.
cofactor–residue, and then with a mandatory `--nac-cutoff`: the default
threshold is the NAC criterion of a cofactor–substrate pair and does not hold
for another pair) and `hbonds` if there is no cofactor either (with a cofactor,
its own with the protein remain). If they arrived through `all` they are skipped
with a warning and recorded in `summary.json` (`omitted_no_ligand`) and in
SUMMARY.md ("Ligand: none"); if you asked for them by name, `analyze` aborts.
`--lig-reactive` also aborts, and `--site-residues` is ignored with a warning
(the local RMSD measures the ligand inside its site). A system declared without
a ligand whose prmtop does have `LIG` aborts: either the topology is not that
one, or you have to pass another `--lig-resname`.

### Why the ligand RMSD is measured "without fitting"

This is the distinction that matters and the reason there are two columns:

- The **receptor** and the **complex** are measured **with fitting**: how much
  the shape changed, discounting the rotation and translation of the whole
  system.
- The **ligand** and the **cofactor** are measured **without fitting**, *after*
  the protein has been aligned. That measures whether they move **inside the
  active site**, which is the real question. An RMSD with fitting on the ligand
  would only say how much the molecule deforms, which with a rigid ligand is ~0
  and tells you nothing.

### Choosing the clustering: algorithm, parameters and atoms

By default `cluster` runs what it has always run, which is also cpptraj's own
default: **hierarchical agglomerative with average linkage**, on the ligand's
**heavy atoms**, **without fitting**, asking for `--clusters 5` and sieving 1
frame in 10. Nothing below changes unless you ask for it.

cpptraj documents four algorithms, and the choice is part of the question:

| `--cluster-algorithm` | What it does | Its own options |
|---|---|---|
| `hieragglo` *(default)* | Merges the two closest clusters until a stopping criterion is met. It **always returns the number you ask for**, whether or not those states exist | `--clusters` *or* `--cluster-epsilon`, `--cluster-linkage {single,average,complete}`, `--cluster-epsilonplot` |
| `kmeans` | Moves `N` centres until the frames stop changing cluster. The cheapest one for a long trajectory | `--clusters` (mandatory), `--cluster-randompoint`, `--cluster-kseed`, `--cluster-maxit` |
| `dbscan` | Density-based: **finds how many clusters there are** and labels the rest as **noise** (cluster `-1` in `clust_*.dat`) | `--cluster-minpoints` and `--cluster-epsilon` (both mandatory), `--cluster-kdist` |
| `dpeaks` | Density peaks (Rodriguez & Laio): centres are points of high density far from other high-density points | `--cluster-epsilon` (mandatory), `--cluster-choosepoints`, `--cluster-distancecut`, `--cluster-densitycut`, `--cluster-noise`, `--cluster-gauss` |

**A parameter of another method aborts.** cpptraj ignores a keyword its
algorithm does not use, so `kmeans` with an `epsilon` ran happily with the
default number of clusters and nobody was told the `epsilon` had done nothing.
Here it stops and names the method the option belongs to.

**The two density methods need a first pass to choose their parameters**, and
that pass clusters nothing — `summary.json` records it as
`"clustered": false` and the methods section says the plot was written and no
clustering was done, so a K-dist run is never mistaken for a result:

```bash
# DBSCAN: the K-dist plot (writes analysis/data/clust_lig_kdist.4.dat)
molechestra analyze -o systems/X --analyses cluster \
    --cluster-algorithm dbscan --cluster-kdist 4
# read epsilon off the plot where the curve flattens; minpoints = K
molechestra analyze -o systems/X --analyses cluster \
    --cluster-algorithm dbscan --cluster-minpoints 4 --cluster-epsilon 1.8

# DPeaks: the decision graph (writes analysis/data/clust_lig_dvd.dat)
molechestra analyze -o systems/X --analyses cluster \
    --cluster-algorithm dpeaks --cluster-epsilon 2.0
molechestra analyze -o systems/X --analyses cluster \
    --cluster-algorithm dpeaks --cluster-epsilon 2.0 \
    --cluster-choosepoints manual --cluster-distancecut 2.5 \
    --cluster-densitycut 30
```

**The metric and the fitting.** `--cluster-metric` picks `rms` (default),
`srmsd` (symmetry-corrected: the equivalent atoms of a phenyl or a carboxylate
stop counting as a change), `dme` (distance matrix) or `qrmsd` (quaternion,
faster). The symmetry correction costs a search over the equivalent atoms for
every pair of frames, and cpptraj's own documentation of the `symmrmsd`
action marks its `nofit` as *"not recommended"*; here it is deliberate,
because the question about a ligand is where it sits.

`--cluster-fit` decides whether the frames are fitted: `auto` (the default)
keeps what the section above explains — the **ligand without fitting** (its
binding mode: *where* it sits) and the **backbone with fitting** (its
conformation). `--cluster-fit fit` on the ligand clusters by the internal
conformation of the molecule instead, which with a rigid ligand says almost
nothing; it warns.

**Two of the metrics cannot answer "where".** `qrmsd` is always a best fit
(cpptraj accepts its `nofit` and reports `best-fit` anyway), and `dme` only
measures distances *inside* the mask: measured on cpptraj V7.6.2, the DME
between a frame and that same frame translated 8 Å is 0.000. Asking for
either of them where the clustering is measured without fitting therefore
aborts: use `rms` or `srmsd`, or say with `--cluster-fit fit` that what you
want is the conformational clustering. When you do, the comment of the
script, the methods section and `summary.json` all say *conformation*, not
*position*.

**The frames that end up in no cluster.** `hieragglo` and `kmeans` put every
frame somewhere, so the fractions of the table add up to 1. `dbscan` and
`dpeaks` label as **noise** whatever does not reach the density they ask for
(cluster `-1` in the `.dat`), and those frames are in no row: `SUMMARY.md`
and the HTML report say how many there are under the table, which is also
where the missing fraction went.

**Which atoms.** The ligand is clustered on its heavy atoms (`:5&!@H=`):
hydrogens add coordinates that mostly say how the methyls rotate. Add them
with `--cluster-include-h`, or write the mask out with `--cluster-mask`
(only with a single ligand in the site). For the protein,
`--cluster-bb-mask` takes `ca` (the default, `@CA`), `backbone` (`@CA,C,N`),
`heavy` (every heavy atom, side chains included) or a cpptraj mask. A mask
written out goes verbatim into the cpptraj command, which is split on blanks,
so it cannot carry spaces: write `:6&!@H=`, not `:6 & !@H=` (that one aborts;
cpptraj would have read it as the mask `:6` plus stray keywords).

**Sieving and reproducibility.** `--sieve N` clusters 1 frame in N and assigns
the rest afterwards; without it the pairwise matrix of a production run does
not fit in memory (`--sieve 0` clusters every frame, and
`--cluster-pairwise-cache disk` is what lets that finish). With
`--cluster-sieve-random` the sieved frames are taken at random, which avoids
beating against a periodic motion: cpptraj seeds that with the **wall-clock
time**, so molechestra passes `sieveseed 42` (the project's fixed seed; change it
with `--cluster-sieve-seed`) and says so in the log. `--cluster-sieve-restore`
and `--cluster-repsilon` say how a sieved frame is put back.

**Diagnostics.** `--cluster-silhouette` writes the silhouette per cluster and
per frame (a cluster entirely below the average means the clustering is poor),
`--cluster-pop-vs-time` the population of each cluster along the trajectory
(whether a state is visited once or all along), and `--cluster-avgout` the
average structure of each cluster in PDB, next to the representatives.
`--cluster-bestrep` and `--cluster-savenreps` change which frame represents a
cluster and how many are written.

### The ligand is also measured against the **site**, not only the protein

Aligning the whole protein and measuring the ligand without fitting has a
problem: if a distant loop or a whole domain moves, the global fit drags the
ligand along and its RMSD rises **without the ligand having moved out of the
pocket**.

That is why `analyze` also does the local measurement. It detects the binding
site — the residues with an atom within 5 Å of the ligand **in the reference** —
and repeats the calculation realigning on those residues:

- `sitio`: how much the pocket deformed;
- `ligando_sitio`: how much the ligand moved **inside** the pocket.

The reading is the comparison between the two ligand RMSDs:

| `ligando` (global) | `ligando_sitio` | what it means |
|--------------------|-----------------|---------------|
| large | small | the ligand did not move: the protein around it did |
| large | large | the ligand really moved |
| small | large | the pocket is rearranging together with the ligand |

If they differ by more than 1 Å, `analyze` says so and tells you which to use.

```bash
molechestra analyze -o systems/X --site-radius 6          # a wider site
molechestra analyze -o systems/X --site-residues '86,222,357,374'   # by hand
```

The site is computed **once** and kept in `analysis/site.dat`; to recompute it,
delete it or run with `--force`. It is done this way and not with cpptraj's
distance mask because cpptraj re-evaluates it **on every frame**: the set of
atoms being fitted would change along the trajectory and the RMSD would mean
nothing.

If the ligand is on the surface and fewer than 4 residues are left, it is
skipped with a warning: with so few atoms the fit is degenerate.

#### Measured on 3ZDN

The automatically detected site is **19 residues** and turns out to be MAO-N's
real active site, aromatic cage included (TRP86, TRP222, TYR357, PHE374,
PHE458). The pocket is rigid (RMSD 0.91–1.15 Å) while the ligand moves 2.2–4.4 Å
inside it, and `ligando_sitio` always comes out equal to or slightly **larger**
than the global one: the ligand's motion is real, not an artefact of the frame.

### The reactive distance

This is the metric that decides whether the dynamics says anything about the
mechanism. A pose can be perfectly stable and at the same time have the reactive
pair 6 Å apart, and then it is not a productive geometry. If the system was
prepared by molechestra, the atoms come out on their own; if not:

```bash
molechestra analyze -o systems/X --reactive-pair 'FAD@N5:LIG@C7'
molechestra analyze -o systems/X --cof-reactive C4N --lig-reactive C1
```

With several copies of the cofactor, one distance per copy is generated. The
productive geometry threshold is 4.0 Å (`--nac-cutoff`), and the summary gives
the **percentage of the time below it**, which is the number to look at.

### How to choose the reactive pair

When what travels is an **H** (hydride or proton), the coordinate that separates
a productive pose from a non-productive one is the distance from the **H to the
acceptor**, not that of the heavy atom carrying it. With `--reaction`, the
default pair is heavy donor → acceptor (Cα···N5, for example) and the H only
enters through the angle. To measure the H coordinate, pass it explicitly:

```bash
molechestra analyze -o systems/X --analyses dist --analysis-dir analysis_h \
  --reactive-pair 'LIG@H6:FAD@N5' \
  --nac-triplet 'LIG@C7:LIG@H6:FAD@N5' --nac-cutoff 2.75
```

`--analysis-dir` leaves the result in a separate folder and reuses the already
stripped trajectories, so there is no need to simulate again (1-2 s per system).

**Why it matters (measured on 3ZDN, MAO-N with FAD, 6 binding modes × 3 replicas
of 50 ns).** The modes with the H pointing the other way *look* almost
productive with the heavy atom and stop looking that way with the H:

| mode | d(C7–N5) (Å) | d(H6···N5) (Å) | Δ |
|---|---|---|---|
| RR_m1 | 4.65 | 5.70 | +1.05 |
| RR_m3 | 4.80 | 5.82 | +1.01 |
| SS_m2 | 4.57 | 5.63 | +1.06 |
| RR_m2 | 4.11 | 3.98 | −0.13 |
| SS_m1 | 4.00 | 3.86 | −0.14 |
| SS_m3 | 4.18 | 3.74 | −0.44 |

With the heavy atom, the six modes form a 0.80 Å continuum. With the H they
split into two groups with a 1.66 Å gap.

Three rules follow from that:

1. **The sign of d(H···A) − d(D···A) is diagnostic and comes for free.** If it
   is positive, the H points away from the acceptor (in 3ZDN, a D–H···A angle of
   12-18°) and that mode is not productive, however close the donor is.
2. **Distance threshold = van der Waals contact of the H with the acceptor.** It
   is the sum of Bondi radii (*J. Phys. Chem.* **68** (1964) 441): H 1.20 +
   N 1.55 = **2.75 Å** for an N acceptor. The 4 Å default is for pairs of heavy
   atoms.
3. **Look at the angle as a distribution.** A transition-state-like threshold
   (≥ 150°) asks for a geometry a ground-state MD at 300 K almost never visits:
   in 3ZDN it gave 13 NAC frames out of 45,000 and did not distinguish any mode
   from zero. The mean angle with its 95 % CI does discriminate (SS_m3 107.4°
   [99.3; 115.5] against SS_m1 89.6° [89.5; 89.7]).

**How far this goes.** This is how the modes are **ranked**: in 3ZDN the ranking
(the SS modes ahead of the RR ones) agrees with experiment (Villamil *et al.*,
*ACS Omega* **8** (2023) 42114). But it **does not give a ΔΔG‡**. Turning
populations into energies with −RT ln P does not resolve the 1-2 kcal/mol of a
typical enzymatic selectivity, and in 3ZDN it even inverts the sign for a couple
of modes. For that you need the barrier (QM/MM), not the ground-state
population. Details in PROJECT.md §12.15 bis.

### Large trajectories

```bash
molechestra analyze -o systems/X --stride 5       # 1 frame out of 5
molechestra analyze -o systems/X --stop-frame 10500   # cut before an event
```

For RMSD/RMSF/PCA, `--stride 5` or `10` is enough and speeds things up a lot.
`--stop-frame` is useful for discarding the part after a dissociation.

### Error bars: what makes an average publishable

This is computed **always**, without asking, because an average without an error
bar cannot be compared with anything. There are three different things and none
replaces the others.

**1. Between replicas.** This is the error that matters when comparing two
systems. Two 95 % intervals are given:

- the **Student** one, which with 3 replicas uses t = 4.303 (not 1.96) and is
  the honest reading;
- the **bootstrap** one, with a fixed seed so that it is reproducible. With few
  replicas the percentile bootstrap cannot go outside the observed range — a
  property of the method, not of the system — so it underestimates; it is there
  to see where the replicas fall.

The **CV** (relative spread between replicas) is also reported. If it exceeds
~30 % in the observable you care about, that observable is not measured yet.

**2. Within each replica (block averaging).** The frames of an MD run are
correlated: 5000 frames are not 5000 data points. The series is split into
increasingly long blocks and you watch how the error of the mean grows until it
flattens out. From that come:

- `g`, the statistical inefficiency = how many frames per independent sample;
- `n effective` = n/g, the data you really have;
- `sem`, the corrected error, against the `naive sem` = sd/√n which is what you
  get if you forget about all this.

The full curve is left in `data/block_averaging.dat`: it is the figure with
which an error bar is justified in a paper, and it **has to flatten out**.

**Per observable**, the report and `summary.json`
(`convergence.per_observable`) put the two things in one row: the mean between
replicas with its 95 % CI (t) and its n, and next to it the `g` and `n/g` of
each replica and their sum. It is the table Grossfield et al. ask for (LiveCoMS
1:5067, 2019). It carries no verdict: the numbers are reported as they come. If
in one replica the block curve is **still rising** at the largest block, or has
too few points to judge (fewer than 40 frames), its `g` comes out as `≥` and its
`n/g` (and the sum) as `≤`: they are bounds, and the real number of independent
samples may be considerably smaller. `summary.json` records it in `no_plateau`
and `methods` declares it.

The plateau criterion is **molechestra's, not a paper's**: it compares the last point
of the curve with the one two doublings earlier, and declares a plateau if the
difference does not exceed their two error bars added in quadrature (the bar,
sem/√(2(m−1)) with m blocks, is Flyvbjerg and Petersen 1989; they judge the
plateau by looking at the plot). Measured on AR(1) series of 2500 points (200
per case): on white noise it marks a bound ~5 % of the time without need; with a
real g of 19 it marks 33 %; with a real g of 66 it accepts 14/200 series as a
plateau, and in those the unmarked `g` is ~32, **half** the real one; with a
real g ≥ 199 it marks all of them. In other words: **a `g` without `≥` does not
guarantee it is exact**; look at the curve in `data/block_averaging.dat`,
especially if the g is a few tens of frames. `convergence.method` says how each
one was computed, with the citation. `summary.json` also records `start_frame`
and `stop_frame`: which part of the production was measured (`--start-frame`
discards the beginning; heating and equilibration are not in `md*.nc`).

The keys of `summary.json` are in English. A `summary.json` written before
2026-11-23 has them in Spanish (`convergencia`, `entre_replicas`, `media`,
`"bb (media, A)"`...): `molechestra methods` still reads it, translating the keys
on the way in with a single old → new table (`molechestra/analysis/legacy_keys.py`),
and running `molechestra analyze` again rewrites it with the English keys. Scripts
of your own that read an old summary can use `load_summary()` from that module.

**3. Cosine content of the PCs.** A random diffusion — that is, insufficient
sampling — produces principal components that are literally cosines (Hess,
2000). A high value does not say there is an interesting collective motion: it
says the PCA is describing a random walk. Above **0.5** that mode cannot go into
a figure as if it were a conformational transition. It is computed per replica,
because the concatenation of several is not a time series.

```bash
molechestra analyze -o systems/X --bootstrap 50000   # more resamples (10000 by default)
```

#### Measured on 3ZDN: why 3 × 50 ns are not enough

| | mean % NAC | 95 % CI (t) |
|---|---|---|
| RR | 1.43 ± 1.14 | [−3.46 · 6.33] |
| SS | 1.23 ± 0.72 | [−1.87 · 4.32] |

The intervals overlap almost completely and both include zero: **with this
sampling the two enantiomers are indistinguishable**. The raw count says it even
more clearly — the reactive population of RR rep1 is 7 frames out of 5000, and
that of SS rep3 is 3.

The block averaging explains why: g = 121–241 with frames every 10 ps, i.e.
correlation times of 1.2 to 2.4 ns. That is **~25 independent samples per
replica**. The naive error underestimated by a factor of 11 to 15.

And the cosine content found that the PC1 of RR rep2 is 0.52: that "dominant
collective mode" (18 % of the variance) is diffusion, not a transition.

### MM/GBSA: the number most often cited wrongly

It is **outside `all`** on purpose. You have to ask for it:

```bash
molechestra analyze -o systems/X --analyses mmgbsa
molechestra analyze -o systems/X --analyses all,mmgbsa      # everything together
molechestra analyze -o systems/X --analyses mmgbsa --mmgbsa-interval 50
```

Before looking at the result, what has to be clear:

1. **It is not a binding free energy.** It has no entropy term, the solvent is
   implicit and there are no explicit waters in the site.
2. **The absolute value is not quoted as an affinity.** The method routinely
   overestimates by tens of kcal/mol.
3. It is only defensible to **compare** similar ligands, in the same receptor,
   with the same protocol, and always with an error bar.
4. It is **single-trajectory**: the receptor is assumed not to change
   conformation on binding.
5. **If the ligand dissociated, the average means nothing.** Look first at the
   ligand RMSD referred to the site.

These five warnings go next to the number in the report, not in a footnote.

What molechestra does for you and usually goes wrong by hand:

- **The Born radii are tied to `igb`.** tleap leaves `mbondi` (the igb=1 one);
  using it with igb=2 or 5 computes the solvation with a different model and
  nothing fails. With `--igb 8` the radii move to `mbondi3` on their own.
- **The box is removed from the topology.** The stripped topology keeps
  `IFBOX=2` and `mmpbsa_py_energy` aborts with *"gb>0 is incompatible with
  periodic boundary conditions"*.
- **The receptor includes the cofactor**: the cofactor is part of the site, not
  of the analyte. It also includes the crystal ions (Zn²⁺, Ca²⁺…), which are
  declared in the log, in the report and in `mmgbsa/params.json`. If the ligand
  coordinates one of those ions, that interaction enters the ΔG as non-bonded
  and with GB, which describe it badly: declare it and look at the
  decomposition.
- **One run per replica**, not the three together: the spread between replicas
  is the only honest error there is.
- **The error is recomputed.** The `Std. Err. of Mean` MMPBSA.py prints divides
  by `sqrt(n_frames)` assuming independent frames; molechestra asks for the per-frame
  CSV and applies block averaging to it.
- **The cache knows its parameters.** If you change `--igb` or
  `--mmgbsa-interval`, it recomputes instead of reusing; the report always
  describes what was actually run. It also knows its trajectory: a replica
  whose stripped trajectory was redone (e.g. a longer production in the same
  folder) gets its MM/GBSA recomputed.

`--mmgbsa-decomp` adds the per-residue decomposition (which residues contribute
to binding). It costs considerably more.

#### Measured on 3ZDN_RR

−26.27 ± 1.55 kcal/mol, 95 % CI [−32.96 · −19.58]. What matters there is not
the value: it is that the **spread between replicas is 5.3 kcal/mol**, larger
than almost any difference you would want to measure between two ligands, and
that the between-replica error is **4 times** the within-replica one. Three
replicas of 50 ns are not enough to rank anything with this method.

### Native contacts (`natcontacts`)

It measures how much a contact network is preserved along the dynamics: within
a group of residues (the fold of a domain, a β sheet) or between two groups (an
interface, a loop against the rest). It uses cpptraj's `nativecontacts` action.
It is **outside `all`**: you have to give it the residues and the cut-off.

```bash
# internal contacts of residues 1-76, excluding pairs 3 or fewer positions apart
molechestra analyze -o systems/X --analyses natcontacts \
    --nc-groups 1-76 --nc-distance 4.5 --nc-resoffset 3

# contacts between two groups (giving --nc-groups already adds the analysis)
molechestra analyze -o systems/X --nc-groups 1-10/60-76 --nc-distance 4.5
```

- **What counts as native:** a pair of heavy atoms closer than `--nc-distance`
  in the reference (`mini3.rst` by default, the starting point of the
  dynamics). In each frame it counts how many of those pairs are still below the
  cut-off (native) and how many new pairs appeared (non-native).
- **Q** = native present / N native in the reference. It is a hard cut-off, not
  the smooth function of Best, Hummer and Eaton (2013).
- **`--nc-distance` is mandatory.** cpptraj's default (7.0 Å) between heavy
  atoms mostly counts trivial contacts, and Q stays near 1 even if the structure
  changes. The cut-off depends on the question: choose it with a source.
- **`--nc-resoffset N`** ignores residue pairs N or fewer positions apart in the
  sequence. Without it only pairs within the same residue are excluded, and with
  a single group the covalent neighbours (i, i+1) come in, which are almost
  never lost. In that case `analyze` warns.
- **With a hard cut-off, Q of the native state does not give 1.** At 300 K the
  pairs that sit near the cut-off in the reference cross it all the time. In
  1UBQ (4.5 Å, resoffset 3) Q stays at 0.68 in a stable dynamics. Compare Q
  between systems or conditions measured with the same criterion, not against 1.
- **With `--ref first`** each replica defines its own native contacts: the Q
  values are not comparable between replicas and do not enter the between-replica
  convergence (SUMMARY.md says so).
- The residues are prmtop numbers. A solvent residue or a box ion aborts,
  because they are stripped before analysing. Two overlapping groups abort too.

SUMMARY.md records, per replica, N, Q (mean, sd and minimum) and the non-native
contacts, together with the residue pairs that lose the most native contacts. In
brackets goes their **retention**: the fraction of the time their native
contacts are maintained, averaged over the atom pairs. Q enters the
between-replica convergence and the block averaging. The raw data are in
`data/rep*_natcont.dat` (the series), `data/rep*_natcont_natives.dat` (one line
per native contact) and `data/rep*_natcont_res.dat` (per residue pair).

### The HTML report

Besides `SUMMARY.md`, `analyze` writes **`analysis/report.html`**: the same
content with the figures inside the file. It is a single self-contained `.html`
— the images are embedded — so it opens with a double click, can be e-mailed
and archived as an attachment, with no image folder that could get separated.

Six figures, and each one is there to answer something:

| figure | what it answers |
|--------|-----------------|
| RMSD | did the ligand move, or did the protein around it? (the two curves superposed) |
| Reactive distance | how long was it close, and with what distribution? |
| **Distance vs angle** | the NAC criterion figure: how many frames satisfy **both** conditions and how many the distance alone was over-counting |
| RMSF | is the site among the most mobile parts of the protein? (the site residues are marked) |
| PC1–PC2 landscape | did the replicas explore the same subspace or each its own island? |
| Block averaging | does the error curve **flatten out**? If it keeps rising, the real error is larger |

matplotlib is optional: without it the report is written anyway, with the tables
and a note on what to install. `--no-html` skips it.

### What it leaves

```
systems/X/analysis/
  report.html             the summary with the figures inside  <- to send
  site.dat                binding-site residues (cached)
  SUMMARY.md              report with all the tables  <- this is what you read
  summary.json            the same, for scripting
  data/*.dat              raw series of each metric
  data/block_averaging.dat  error vs block size curve
  mmgbsa/                 MM/GBSA topologies, input and results
  cpptraj/*.in            the cpptraj scripts, one per step
  cpptraj/*.log           their output
  clusters_lig/lig.c*.pdb one PDB per binding mode
  clusters_bb/bb.c*.pdb   the same for the backbone (with --cluster-backbone)
  rep*_strip.nc           solvent-free trajectories (cached)
  strip.prmtop            solvent-free topology
```

The `.in` files are left on purpose: they are **the record of what was
computed** and can be re-run by hand with
`cpptraj -i analysis/cpptraj/02_rmsd_rep1.in` without going through molechestra.

### Warnings worth reading

`analyze` does not only compute: it warns when the result does not support what
you wanted to show.

- If the ligand reaches more than 5 Å of RMSD, it warns that it **may have
  dissociated**.
- If the reactive distance is below the threshold **less than 10 % of the
  time**, it warns that the geometry is **not productive** and that the starting
  docking pose may be badly chosen.
- If the **95 % CI of an observable includes zero**, it warns that it is not
  distinguishable from zero and therefore not from another system's either.
- If an observable **varies by more than 30 % between replicas**, it warns that
  it cannot be compared against another system.
- If **fewer than 10 independent samples** are left, it warns that the average
  rests on very few data.
- If a **principal component has a cosine content ≥ 0.5**, it warns that the
  mode is random diffusion and not a conformational transition.
- If the ligand RMSD **differs by more than 1 Å** between the global frame and
  the site frame, it says which of the two to read and why.

It also reads what cpptraj wrote, because **cpptraj returns 0 even when an
action fails**:

- the log is read looking for `Error:`, for the warnings that mean "this file
  came out empty" (a mask that selects nothing — including the
  `Setup incomplete for` that every action prints, each with a different
  reason —, a set with no data, a residue **missing atoms**: a DSSP without
  amide hydrogens returns the whole table as zeros saying only that) and for
  the failures cpptraj prints *without* a prefix, in the middle of its progress
  bar (`reroute(): cusp edge mismatch`, which `molsurf` prints on the frame
  whose surface failed);
- the tables cpptraj says it wrote are read looking for values that cannot be
  true. A `nan` **aborts** in any of them. A **negative** number aborts in the
  tables of the actions whose value cannot be negative because of what they
  compute (`rms`, `radgyr`, `atomicfluct`, `distance`, `angle`, `molsurf`,
  `nativecontacts`, `hbond`, `secstruct`): a failed action leaves `-1.0000`
  behind and that number would go into a published mean. The message names the
  file, the column and the row — the row is the index in the **stripped**
  trajectory, so with `--stride` it is not the frame of the production.
  A dihedral, a PCA projection or a cluster number is **not** judged: there a
  negative value is a measurement;
- a table of one of those actions that comes out **all zeros** is a warning,
  not an abort: it can be that there is genuinely nothing there (a ligand that
  left the pocket) or that the masks selected the wrong atoms, which cpptraj
  does not warn about.

What this does **not** cover: whatever `runanalysis` writes (the PCA and the
clustering tables) is not declared by cpptraj as a data file, and neither are
the `avgout` of the hydrogen bonds nor the atom list of the binding site. They
are not read.

---

### Distance alone overestimates the productive geometry

`dist` on its own measures the distance between the reactive atoms and reports
the % of time below `--nac-cutoff` (4 Å). That is **not** the *near attack
conformation* criterion: the original definition (Lightstone and Bruice, 1994)
requires the atoms to be at van der Waals contact distance **and** at an angle
close to the transition state's. A pair can be 3.5 Å apart with the hydride
pointing the other way, and it would count as productive.

```bash
# hydride transfer: the angle is measured at the H and has to be ~180
molechestra analyze -o systems/X \
  --nac-triplet 'NDP@C4N:NDP@H4N:LIG@C1' --nac-angle 150

# nucleophilic attack on a carbonyl/iminium: Burgi-Dunitz trajectory
molechestra analyze -o systems/X \
  --nac-triplet 'LIG@N1:LIG@C1:NDP@C4N' --nac-angle 90:130
```

| Option | What it does |
|--------|--------------|
| `--nac-triplet 'RES@A:RES@B:RES@C'` | The three atoms of the angle; **it is measured at B** |
| `--nac-angle 'MIN[:MAX]'` | Range in degrees. `150` = 150–180 |
| `--nac-cutoff` | Distance threshold (4 Å by default) |

The report adds a table with `% dist ok`, `% angle ok`, **`% NAC`** and — the
column that matters — **how much looking at the distance alone was
overestimating**. If the difference exceeds 10 points, a warning is printed.

Without `--nac-angle` the criterion is the distance alone, and the report says
so explicitly.

### Prochiral face: predicting the stereoselectivity

For a prochiral substrate, what decides the enantiomeric excess is **which
face** is attacked. It is measured with the sign of a
donor–acceptor–substituent–substituent dihedral:

```bash
molechestra analyze -o systems/X \
  --nac-triplet 'NDP@C4N:NDP@H4N:LIG@C1' --nac-angle 150 \
  --nac-face 'NDP@C4N:LIG@C1:LIG@N1:LIG@C9'
```

The report gives the % of NAC frames on each face, the ratio between the two and
the excess. The face is counted **only over the frames that are already NAC**:
which side the ligand passes on when it is not in a reactive geometry says
nothing about the product.

> molechestra does **not** label them pro-R / pro-S. That depends on the CIP
> priorities and on the atom order you passed in `--nac-face`, and assigning it
> wrongly would be worse than not assigning it at all. What predicts the
> stereoselectivity is the **ratio** between the two populations; which is which
> is settled once by looking at a representative frame.

#### Measured on the 6 real 3ZDN trajectories

C7–H6 → FAD N5 transfer, criterion distance < 4 Å **and** angle ≥ 150°:

| system | replica | % < 4 Å | % NAC (150°) | overestimate | mean angle |
|---------|---------|---------|--------------|--------------|------------|
| RR | rep1 | 9.3 | **0.14** | 9.1 | 84.7° |
| RR | rep2 | 47.4 | **0.46** | 47.0 | 109.5° |
| RR | rep3 | 59.7 | **3.70** | 56.0 | 111.7° |
| SS | rep1 | 14.2 | **1.08** | 13.1 | 119.2° |
| SS | rep2 | 10.8 | **2.54** | 8.2 | 124.3° |
| SS | rep3 | 6.9 | **0.06** | 6.8 | 100.1° |

Distance alone was overestimating by between 7 and 56 points. RR rep3 goes from
an apparent 59.7 % of productive geometry to **3.7 %**. The substrate approaches
the FAD but the hydrogen being transferred points the other way almost all the
time.

Details and threshold sensitivity in `ANALISIS.md`.


## 9. The library: not repeating work

The expensive part of preparing a system is computing parameters: the RESP
charges (Psi4, from seconds to half an hour depending on size) or, with
`--am1bcc`, the AM1-BCC ones (`sqm`). molechestra stores everything it computes and
reuses it.

**What is stored:**

| Thing | Key | When it is reused |
|-------|-----|-------------------|
| Ligand 3D geometry | InChIKey + seed | The same ligand, even if the SMILES is written differently |
| Ligand parameters | residue name + InChIKey + charge + force field + charge level | The same ligand, same charge, same force field, same level (RESP or AM1-BCC) |
| Cofactor parameters | residue name + charge + force field + charge level + atom count | The same cofactor, **or the same one under another name** (§4.6) |
| Hand-registered cofactor packages | name | `--cofactor NAME` |

Storing the geometry is not only about saving time: **it fixes the atom names**,
which every later stage carries along. The same ligand enters every system of
the project in the same way.

### 48 antimicrobials that already come parameterised

molechestra ships **48 ready ligands** in `cofactors/published/ligands/`: most
commonly used antibiotics, with their **published RESP HF/6-31G(d) charges**
by Malloci *et al.* (*Molecules* **2015**, 20, 13997-14021,
[doi:10.3390/molecules200813997](https://doi.org/10.3390/molecules200813997),
CC BY 4.0). Penicillins, cephalosporins, carbapenems, quinolones,
tetracyclines, oxazolidinones, monobactams, β-lactamase inhibitors and efflux
pump inhibitors.

**You do not have to do anything to use them.** If your `--smiles` is that of
the species they parameterised (the majority one at physiological pH), `param`
finds it on its own and saves you the QM, which is the expensive part. In the
log you see:

```
params: PUBLISHED ligand shipped with molechestra (LIG-...-gaff2). Charges: published (HF/6-31G(d), Merz-Kollman grid). Source: Malloci, G.; ...
```

The SMILES of each one is in
`tools/antimicrobial_library/compuestos.csv`, with its InChIKey and
its key. If the SMILES you pass is a different species (another protonation,
another tautomer), the key does not match and molechestra parameterises it normally:
there is no risk of being handed the parameters of a different molecule.

Two things worth knowing:

- **The charges are theirs; the atom types and the `frcmod` were regenerated by
  molechestra with GAFF2** (theirs were GAFF1). It is declared field by field in each
  entry's `meta.json`. None of the 48 has guessed parameters (zero `ATTN` lines
  from `parmchk2`).
- **Their geometry is not ours**: they computed the ESP on a geometry optimised
  at B3LYP/6-31G(d,p) with PCM, and molechestra computes it on the input one. The ESP
  level and the grid do coincide. If you want to recompute everything with
  molechestra's protocol, `--refresh-params`: your version goes into the local cache
  and **beats** the published one.

**Commands:**

```bash
molechestra params                                   # see everything stored
molechestra params --list --cofactor-names           # + the cofactor name table
molechestra params --add-ligand "CCO"                # preload a ligand
molechestra params --add my_cof --cofactor-prep ...  # register your own cofactor
molechestra params --remove <key>                    # delete an entry
```

### Published parameters that already come included

Besides what it computes, molechestra **ships cofactor parameters taken from the
literature**, ready to use without downloading or registering anything:

```bash
molechestra all --cofactor nadph-ryde ...
```

| Name | Species | Charges | Recommended? |
|------|---------|---------|--------------|
| `nadph-ryde` | NADPH (−4, 74 atoms) | **RESP / RHF/6-31G\*** | **Yes** |
| `nadp-ryde` | NADP⁺ (−3) | RESP / RHF/6-31G\* | Yes |
| `nadh-ryde` | NADH (−2) | RESP / RHF/6-31G\* | Yes |
| `nad-ryde` | NAD⁺ (−1) | RESP / RHF/6-31G\* | Yes |
| `nadh-walker`, `nad-walker` | NADH, NAD⁺ | RESP + CHARMM bonded terms | A valid alternative |
| `fmn-suhnel` | FMN (−2) | RESP (parm94) | Careful with the format |
| `fadh-stuchebrukhov` | FADH⁻ (85 atoms) | RESP / HF/6-31G\* | **Withdrawn pending verification**: its charges sum to −1 and the species is −3; asking for it with `--cofactor` aborts |
| `nadph-gready` | NADPH | RESP but **non-integer charges** | **Not usable as is** |

**Are they better than what molechestra computes?** It was measured for NADPH,
comparing per atom group against Ryde's charges: molechestra's own RESP departs by
**0.163 e** (RMS) and the AM1-BCC/ABCG2 by **0.248 e**, which also had the
nicotinamide N1N with the wrong sign. The in-house RESP is considerably better
than AM1-BCC, but **for NADPH the published set is still the best option**.

The reason: Ryde's `NPH` has exactly 74 atoms and charge −4, the same species
molechestra produces, with RESP charges fitted on this molecule's HF/6-31G\*
electrostatic potential, just like the in-house RESP. But on top of that the
nicotinamide's bonded terms come from the literature instead of being filled in
by analogy by `parmchk2`, and the set has already been used in published MD of
alcohol dehydrogenase, lactate dehydrogenase and DHFR. The in-house RESP uses a
single conformation (the crystal's), and that is why it differs most in the
ribose carbons.

**The caveat:** they were developed for ff94 and we use ff14SB. Mixing is common
and accepted practice, but **it has to be declared in methods**.

**For FAD, oxidised or reduced, there are no usable published parameters** (the
FADH⁻ from the Manchester database is withdrawn). There, molechestra's own
calculation is used, RESP HF/6-31G(d).

> The full detail — provenance, level of theory, the citation for each set and
> the **naming traps** (the `FADH-.lib` defines a unit called `FAD` that is NOT
> oxidised FAD; in Walker's set the unit names are swapped with respect to the
> PDB codes) — is in `molechestra/cofactors/published/README.md`. It is worth reading
> before using them in production.
>
> `cofactors/nadph.prep` and `nadph.frcmod` are **placeholders** (tleap aborts
> if it sees them). For NADPH use `--cofactor nadph-ryde`.

**Where it lives** (in order of priority): `--params-dir DIR`, the
`MOLECHESTRA_PARAMS_DIR` variable, the package's cofactor folder, or
`~/.molechestra/cofactors`.

**To ignore it or redo it:** `--no-param-cache` (all of it),
`--no-struct-cache` (geometries only), `--refresh-params`, `--refresh-struct`.

---

### 9.5 Publishing: methods, environment and data deposit

Three commands, in this order, and the work is ready to send.

```bash
molechestra env      -o systems/X      # what it was run with
molechestra methods  -o systems/X      # the methods section
molechestra bundle   -o systems/X --zip   # the Zenodo deposit
```

#### `molechestra env` — what it was run with

It leaves in `environment/`:

| file | what it is |
|---|---|
| `versions.json` | version **and path** of each binary, Python modules, hardware, GPU and driver, code digest |
| `environment-export.yml` | the conda environment, readable |
| `conda-explicit.txt` | the exact conda environment, with the URL of each package |
| `Apptainer.def` | container recipe |

The **path** of each binary is not decoration: it is what shows that on a
typical workstation `pmemd.cuda`, `tleap` and `cpptraj` come from a
hand-installed `~/amber26` while `parmed`, `vina` and `MMPBSA.py` come from the
conda environment. A `conda list` would have shown only half of it.

The **code digest** acts as a version number: the repository may live without
git, so there is no commit to cite. It is the sha256 of each source file
combined into one; two runs with the same digest ran the same program.

The `Apptainer.def` states explicitly that **licensed Amber cannot go inside the
image** (it is paid-licence) and how to mount it from outside. The preparation
pipeline and the analysis work entirely inside the container.

#### `molechestra methods` — the methods section

It is written by reading what the pipeline **recorded while it ran**: force
field, water model, buffer, ions, measured salt, atom count, net charge,
thermostat, barostat, time step, replicas, seeds, everything.

Two rules that make the text trustworthy:

- **It only states what is on record.** What is missing comes out as
  `[TO BE COMPLETED: ...]`, and at the end there is a list of everything left to
  complete. A methods section that says "Langevin" because that is the default,
  when the run used Berendsen, is worse than a gap.
- **It cites only what was used.** If there was no MM/GBSA, Miller does not
  appear; if the water was TIP3P, OPC does not appear.

It comes out in English (`--lang es` for Spanish) because that is where it gets
pasted. Run `molechestra env` first: that way the text includes the table of exact
versions.

Next to the text it leaves the **build table** (`ASSEMBLY.json`, and the same
table in Markdown at the end of `METHODS.<lang>.md`), which is what the
reproducibility checklist of *Communications Biology* 6:268 (2023) asks for:
box (shape, dimensions, buffer, minimum separation from the image), NATOM,
waters, salt ions, real and requested salt, net charge, force fields for
protein, water, ions, ligand and cofactor with their charges, the package of
each bonded metal site (ZAFF, Fe4S4, MCPB, heme), pH and protonation states (the
alternative states counted in the prmtop, plus those fixed with `--res-state`,
the renamed ones and the detected SG-SG pairs), dt, HMR, SHAKE, cut-off,
thermostat and barostat with their parameters, replicas, seeds and versions.
Each stage (`mini1.in` … `md.in`) has its row with the type (minimisation, NVT,
NPT), steps, dt, temperature, thermostat, barostat, cut-off and the weight and
mask of the restraints, **read from the `.in`**: if you edited one by hand, the
table says so. The cut-off and the minimisation restraints in the methods text
come from those same `.in` files.

A row without a value says **which of the three things** is going on, because
they are not the same:

- **"not recorded"**: the datum should be in some file and is not. It is the
  only one that gets completed by hand, and the only one repeated in the "Not
  recorded in any file: …" footer at the end of the table. It is never filled in
  with a program default.
- **"none"**: the stage measured it and the answer is zero. A system without
  disulfides says "none" in the SG-SG pair row, not "not recorded": the first is
  a result, the second would be a debt that does not exist.
- **"not applicable"**: the question makes no sense for this system. A system
  without crystal metals has no metal ion model to declare.

In `ASSEMBLY.json` the three states are three lists (`faltantes`, `ninguno`,
`no_aplica`) with the name of each row.

#### `molechestra bundle` — the deposit

It gathers what is needed to **repeat** the work: inputs, topology, every `.in`
file (including the per-replica ones, with their seed already substituted), the
state, the complete analysis and the environment fingerprint. And it adds three
things:

- **`CHECKSUMS.sha256`** of everything, in `sha256sum -c` format. A deposit
  without checksums does not let you prove that what was downloaded is what was
  uploaded.
- **`CONTENTS.md`**, explaining what each file is for and how to rebuild the
  environment. A zip with 275 unexplained files is not reproducible.
- **`zenodo.json`** with the form's fields already filled in with what can be
  deduced; what cannot, marked `[TO BE COMPLETED: ...]`.
- **`ASSEMBLY.json` and `ASSEMBLY.md`**, the build table (the same one as
  `molechestra methods`), generated at that moment from the system's files.

**The docking goes in whole** (`docking/`): `lig.sdf` (the 3D ligand that came
out of the SMILES), `receptor.pdbqt`, `lig.pdbqt`, `dock_out.pdbqt`, the poses
of each independent run (`dock_out_pocket<N>_run<M>.pdbqt`) and
`dock_candidates.json`. Without those the docking can be read in
`dock_energies.json` but not redone or checked. They are KB.

**The deposit carries no user names.** It is public: the home of any absolute
path is rewritten as `~` throughout the package — JSON, Markdown, `.sh` and logs
included — before the checksums are computed. What is useful about the path is
kept: `~/amber26/bin/pmemd.cuda` can still be told apart from
`~/anaconda3/envs/molechestra/bin/tleap` and from `/usr/bin/cpptraj`. The log says
how much was sanitised. The files in the work directory are not touched: only
the copy that goes into the deposit.

**The starting structure** goes into `preparation/`. `separate` leaves a copy in the
work directory (`input.cif` or `input.pdb`) and the deposit takes that one,
so it does not depend on where the original file was.

The same happens with the other inputs passed **by path**: the ligand's
reference geometry (`--ref-pdb`, which `param` computes the charges with) is
kept as `ref_param.pdb`, the cofactor map (`--cofactor-map`) as
`cofactor_map.<ext>`, the `--config` file as `config.<ext>`, and the protein
given instead of the previous stage's output as `protein_input.<ext>`
(`--protein`, for `protonate`) or `protein_h_input.<ext>` (`--protein-h`, for
`recprep`), each with a `<name>.origin` next to it saying what the original was
called. The stages work against those copies and the deposit carries them in
`preparation/`. Changing the content of `--ref-pdb`, `--protein` or
`--protein-h` makes `param`, `protonate` or `recprep` run again, even with
`--skip-existing` and even if the path is the same. Re-entering a system
without the flag reuses the copy, not the path that was typed, and for
`--protein`/`--protein-h` the log says so with a WARNING: that copy keeps
replacing the previous stage's output even if that stage is redone (another
structure, other `--chains`). Passing `protein_raw.pdb` explicitly does not undo
it (it only freezes that version as the copy): to go back to the previous
stage's output, prepare the system from scratch in a new `-o`.

> In systems prepared with an earlier version that copy **does not exist** and
> all that is left of the structure is the path it was run with, sometimes
> relative to a directory that no longer exists. `bundle` looks for it there,
> and if it does not turn up it warns with a WARNING and the missing name: the
> deposit is left without the pipeline's input. What is not there cannot be
> recovered; if you still have the original file, copy it into the work
> directory (or by hand into the deposit's `preparation/`) before building the
> package.

**The final coordinates always go in**: the last production restart of each
replica (`rep*/md.rst`, or with chunks the highest-numbered `md.NNN.rst`; never
a `.rst.tmp`) goes to `final_coordinates/repN/`. They are a few MB per
replica.

**Trajectories are left out by default.** In 3ZDN they are 51.1 GB against
59.7 MB for everything else, and with the topology, the `.in` files and the
seeds the MD runs again identically. `--include-trajectories` adds them (mind
Zenodo's 50 GB limit).

Before uploading, complete the `[TO BE COMPLETED: ...]` entries of `zenodo.json`:
authors, institution, ORCID, licence and the article's DOI.

---

## 10. Option reference

Every option works for `all` and for each stage on its own. `molechestra <stage>
--help` lists them.

### General

| Option | Default | What it does |
|--------|---------|--------------|
| `-o`, `--output` | `work` | Working folder |
| `--system-name` | `SYS` | Name of the topology (remembered in `state.json` on re-entry) |
| `--config` | — | YAML/TOML with defaults (the command line wins) |
| `--verbose` / `--quiet` | — | More output (each tool's, line by line) or only warnings and errors |
| `--skip-existing` | — | Skip stages that are already valid |
| `--force` | — | Recompute everything |

### Input

| Option | What it does |
|--------|--------------|
| `--trim-plddt` | Predicted structure: trim the TAILS with pLDDT below this value |
| `--structure` | `.cif`/`.pdb` structure. **Prefer the RCSB `.cif`** |
| `--smiles` | Ligand SMILES, the reactive species |
| `--no-ligand` | Protein alone (+ cofactor): no ligand and no docking (§6.5) |
| `--lig-in-str RESNAME` | The ligand is already in the structure (crystal or an earlier docking): its pose is used, no docking (§6.5.1). With several copies, `--ligand-ref-copy CHAIN[:RESID]` |
| `--chains` | Protein chains to keep (`A` or `A,B`) |
| `--protein`, `--protein-h`, `--ref-pdb`, `--prmtop`, `--inpcrd` | Alternative inputs for starting at an intermediate stage (`--protein-h` has to bring the H atoms: with none, `recprep` aborts) |

### Cofactor

| Option | What it does |
|--------|--------------|
| `--cofactor-resname` | Resname in the structure (`NDP`, `FAD`…) |
| `--cofactor-chains` | Copies to use (default: all) |
| `--no-cofactor` | Apo mode |
| `--cofactor-charge` | Force the charge instead of deducing it |
| `--cof-reactive` | Reactive atom (default `C4N`; in flavins, `N5`) |
| `--cofactor` | Use a registered package by name |
| `--cofactor-prep/-lib/-frcmod/-map/-lib-resname` | Your own parameters |
| `--no-cofactor-param` | Do not parameterise it automatically |
| `--ignore-het` | Carry on even if important HETATM records get discarded |
| `--metal-sites {auto,mcpb,off}` | **Bonded** metal sites with the seven packages that ship: three taken from outside (Fe4S4, ZAFF Zn, P450 heme with `--heme-state fe3-hs`) and four derived here with MCPB.py + Psi4 ([Fe2S2] and [Fe3S4], with `--fes-state`). `auto` (default) builds the site if it matches a package; `mcpb` additionally builds, with MCPB.py + Psi4, what has no package: the monatomic metals and the hemes b/c |
| `--mcpb-metals EL[,EL]` | With `mcpb`: only those elements go to MCPB; the rest, `--keep-ions` or abort |
| `--mcpb-reuse-similar` | With `mcpb`: reuse, without QM, a site already computed in another protein with the same chemistry (§7.3) |
| `--mcpb-no-opt` | With `mcpb`: do not optimise the small model; Hessian at the crystal geometry (§7.3) |
| `--mcpb-stability-maxiter N` | With `mcpb` and an open-shell metal: iteration limit of the Psi4 stability analysis (`SOLVER_MAXITER`, default 100) (§7.3) |
| `--mcpb-no-scf-aids` | With `mcpb`: an SCF that does not converge stops at once, without the ladder of convergence aids (SOSCF, damping, level shift) (§7.3) |
| `--metal-site-params DIR` | A metal site with parameters you provide (`site.json` + `.mol2`/`.frcmod`), checked against the crystal and cited in `methods` with their sha256 (§7.3) |
| `--heme-reference CHAIN:NUM` | With `mcpb` and several equivalent hemes c: the one that gets the QM; the others receive its parameters. Default: the first in the order of the structure (§7.3) |
| `--mcpb-fc {seminario,empirical}` | With `mcpb`: metal force constants from Seminario (default) or MCPB's empirical ones (§7.3) |
| `--mcpb-water-angle {seminario,gaff2}` | With `mcpb` and a water on the metal: its H–O–H angle from Seminario or the `hw-ow-hw` of `gaff2.dat`. The default follows the mode: `gaff2` with `--mcpb-fc empirical` and `--mcpb-no-opt`, `seminario` otherwise (§7.3) |
| `--metal-charge EL=Q` / `--metal-spin EL=M` | Metal charge and multiplicity for MCPB (`CU=2`). Mandatory for Fe, Cu, Mn, Co, Ni |
| `--zn-water {h2o,oh}` | Zn with 3 His + water: the water is H₂O (ZAFF 6) or OH⁻ (ZAFF 7) |

### Box and docking

| Option | Default | What it does |
|--------|---------|--------------|
| `--center-on` | cofactor / pocket | Where to centre the box |
| `--center-atom` | `C4N` | Atom that centres the box (without it and without C4N: the species' reactive atom, or the cofactor centroid) |
| `--center-xyz`, `--box` | — / 20 Å | Explicit centre and size. `--center-xyz` on its own already implies `--center-on xyz`; with another `--center-on` it is ignored and you are warned. A negative x goes with `=`: `--center-xyz=-9.5,48.7,38.1`. Without `--box` and without fpocket, the 20 Å box grows on its own if the ligand does not fit with a 4 Å margin |
| `--ligand-ref-resname` | — | Resname of the co-crystallised ligand, with `--center-on ligand` |
| `--ligand-ref-copy` | — | With `--center-on ligand` and **several copies** of the ligand, which one to use (`B` or `B:401`). Without this, with more than one copy `separate` aborts and lists them: the centroid of all of them is none of the sites (in a dimer it lands in the middle of the protein) |
| `--pockets` | `1` | How many fpocket cavities to use |
| `--review-pocket` | — | Choose the cavity by hand |

### Docking parameters

The defaults are a **publishable preset** (see §4.5). Everything can be changed,
and any explicit flag beats the preset.

| Option | Default | What it does |
|--------|---------|--------------|
| `--dock-engine` | `vina-cpu` | Which engine docks: `vina-cpu` (AutoDock Vina through its Python API) or `vina-gpu` (the AutoDock-Vina-GPU 2.1 binary). See "The docking engine" below |
| `--dock-preset` | `publication` | `screen` / `publication` / `exhaustive` / `legacy` |
| `--exhaustiveness` | `32` | Vina's search effort. **Does not apply with `--dock-engine vina-gpu`** |
| `--poses` | `20` | Maximum poses to return |
| `--energy-range` | `4.0` | Energy window (kcal/mol). **Vina's own default is 3.0 and it drops poses silently** |
| `--min-rmsd` | `1.0` | Minimum separation between poses (Å) |
| `--dock-runs` | `3` | **Independent** runs per box, to measure convergence |
| `--spacing` | `0.375` | Grid spacing (Å) |
| `--dock-cpu` | `0` | CPU threads Vina may use; `0` = every core of the machine, which is what the Vina API does on its own. It does **not** change the result (F237 measured the same 20 poses with 0, 8, 16 and 24 threads, on ONE single-ligand system): it is there so a shared machine is not taken whole, like `--resp-cores` for Psi4. With `--dock-engine vina-gpu` it **aborts** instead of being ignored (that engine has `--gpu-thread`, which is another thing) |
| `--max-evals` | `0` | Cap on evaluations (0 = no cap) |
| `--seed` | `42` | Seed of the first run |
| `--sf` | `vina` | `vina` / `vinardo`. AD4 is not there: Vina 1.2 does not accept it with a rigid receptor |
| `--flex-residues` | — | **Opt-in**: dock with those side chains flexible (`"A:45,B:23"`). The receptor is then prepared by meeko, not obabel: see "Flexible side chains" below |
| `--flex-templates` | — | Only with `--flex-residues`: extra residue templates for meeko (`--add_templates`) |
| `--extra-ligand` | — | **Opt-in**, repeatable: another different ligand docked at the same time in the same box (`"CCO:ETH"`). See "Several different ligands at once" below |
| `--dock-waters` | `none` | Waters from `--keep-waters` that enter the rigid receptor: `none`, `metal` (those coordinating an ion from `--keep-ions`, **not counting the alkali metals**) or `all`. molechestra builds their H atoms with the TIP3P geometry: pointing away from the ion, or with a fixed convention if they coordinate none (§7.3) |
| `--metal-water` | `auto` | Species of the first-shell water that enters the receptor: `h2o` (2 H) or `oh` (hydroxide, 1 H). `auto` builds a µ-hydroxide where there is a source for it (bridging **two Zn** ions) and raises a WARNING where there is not. It does not change the Vina score, but it does change the declared species (§7.3) |

### The docking engine (`--dock-engine`)

molechestra knows how to dock in two ways. Both leave the same files
(`dock_out.pdbqt` and `dock_energies.json`), so the rest of the pipeline does
not change.

**`vina-cpu` (default).** AutoDock Vina 1.2.x through its Python API. It is the
engine with which **all of the project's docking validation** was done (Astex
redocking, PoseBusters, the publishable presets), so it is the one that rules.
There is nothing extra to install: it comes in the `molechestra` env.

**`vina-gpu` (optional).** The **AutoDock-Vina-GPU 2.1** binary
(DeltaGroupNJUPT, Apache-2.0). It is much faster, but **the project's
validation has not been redone with it**: use it knowing that.

You have to compile it by hand (there is no conda package and no pip wheel): it
needs boost 1.77 and the OpenCL of the GPU driver.

```bash
git clone https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1
cd Vina-GPU-2.1/AutoDock-Vina-GPU-2.1
# adjust BOOST_LIB_PATH, OPENCL_LIB_PATH and GPU_PLATFORM in the Makefile
make clean && make source   # 1st time: compiles and leaves the Kernel*_Opt.bin
make clean && make          # fast build, which reuses them
export MOLECHESTRA_VINA_GPU=$PWD/AutoDock-Vina-GPU-2-1
```

After that `molechestra dock -o SYS --dock-engine vina-gpu` is enough (or
`--vina-gpu-bin PATH` if you would rather not use the environment variable).

**`--exhaustiveness` does not exist in this engine.** In Vina CPU that number is
the count of independent Monte Carlo searches; in Vina-GPU that count is 1 and
the parallelism comes from the *docking lanes*. molechestra does **not invent** an
equivalence: if you pass `--exhaustiveness` together with `--dock-engine
vina-gpu`, it tells you that it does not apply and uses the engine's own
parameters.

| Option | Default | What it does |
|--------|---------|--------------|
| `--vina-gpu-bin` | `$MOLECHESTRA_VINA_GPU`, otherwise the PATH | Path to the binary |
| `--gpu-thread` | `8000` | *Docking lanes* in parallel. **It is the published parameter**: Table I of Tang et al. (Vina-GPU 2.1) gives `thread 8000` for AutoDock-Vina-GPU 2.1. **Minimum 1000**: below that the binary aborts on its own, so molechestra stops earlier (`thread must be at least 1000`). Upstream recommends < 10000 |
| `--gpu-search-depth` | `0` | Monte Carlo iterations per lane. `0` = the binary's own heuristic, which depends on the ligand, and **is the published configuration** (Table I: "search depth heuristic"; the heuristic is Eq. 8 of the paper). Raising it is an experiment with no published backing |
| `--gpu-box-limit` | `30` | Largest box edge **your** binary supports: **only 30 or 70**, which are the two ways of compiling it (`-DSMALL_BOX` / `-DLARGE_BOX`). The flag **declares** how you compiled it, it does not enlarge anything: declaring 70 with a `-DSMALL_BOX` binary hands the kernel a box it cannot address (fixed-size arrays in `kernel2.h`), and an out-of-range write in a kernel can return numbers instead of an error |

**What this engine cannot give** (and why molechestra aborts before touching the
GPU, instead of handing you something else): `--sf vinardo` (it has no scoring
option), a `--spacing` other than 0.375 Å or a `--min-rmsd` other than 1.0
(they are fixed inside the binary), and `--max-evals` (it does not exist). For
any of those, `--dock-engine vina-cpu`.

**The rings that Meeko opens do not work with this engine.** To be able to
sample a ring, Meeko **opens** it and marks the ends with glue atoms
(`G0`/`CG0`). It happens to any **non-aromatic ring of 7 atoms or more** (its
`min_ring_size`, default 7): you do not need a macrocycle, a benzodiazepine
already qualifies. Vina CPU understands them; Vina-GPU 2.1 does not have them
in its type table and aborts while reading the ligand. molechestra detects it before
invoking the binary and tells you (F233), instead of leaving you an
unexplained `exit code 1`.

**Ligands that are too large are stopped before the GPU, too** (F931). The
compiled kernel fixes `MAX_NUM_OF_ATOMS 130` and `MAX_NUM_OF_LIG_TORSION 48`
(`OpenCL/inc/kernel2.h`) and checks them with `>=`, so 129 atoms are the most
that go through. molechestra counts the atoms and the rotatable bonds of the
prepared PDBQT and aborts with the name of the ligand: docking it alone, the
binary would throw after taking the GPU, and inside a screening it would be
skipped with a line of `stderr` nobody reads.

#### Massive screening: one invocation per batch (`--gpu-screen`)

Docking a library of thousands of ligands one process at a time wastes most of
the GPU time: every process takes ~11 GB of the card, rebuilds the affinity
grids of the **receptor** and reloads the OpenCL context, and they cannot
overlap (see the lock below). The binary itself takes a whole directory of
ligands in one go (`--ligand_directory` / `--output_directory`, documented
upstream), and the grids are then built **once per batch** instead of once per
ligand.

```bash
molechestra batch --smiles-file library.smi --structure prot.cif \
    --cofactor-resname FAD --cof-reactive N5 --center-atom N5 \
    --dock-engine vina-gpu --gpu-screen \
    --box 20,20,20 --dock-preset screen \
    -o screening --to dock --continue-on-error
```

What `--gpu-screen` changes: `batch` prepares **every** substrate up to
`recprep` (the stage that writes `receptor.pdbqt`), then docks them in grouped
invocations, and then goes on from `dock`. The `dock` stage is still the one
that measures convergence and writes `dock_energies.json`,
`dock_candidates.json` and `state.json`: it just finds the poses already
computed (and says so in the log).

| Option | Default | What it does |
|--------|---------|--------------|
| `--gpu-screen` | off | Dock the library in groups, with one invocation of the binary per batch |
| `--gpu-batch-size` | 200, a number **chosen, not measured** (nobody has measured the host footprint per ligand of this binary: see F930) | Ligands per invocation. The binary writes the poses only at the **end** of the invocation (upstream issue #75), so a batch that dies is a batch you lose |
| `--gpu-mem-limit` | the machine's `MemAvailable` | Host memory budget in MiB. The peak of each invocation is measured with GNU `/usr/bin/time -v`, which reports the maximum resident size of **that invocation and of nothing else**, and the following batches are shrunk so that they fit. On a machine without GNU time there is no peak: molechestra says so and uses `--gpu-batch-size` as given |

A pose that came out of a grouped invocation is reused by the `dock` stage
**only** if you asked for `--gpu-screen` again, if you did not pass `--force`,
and if the receptor, the box, the parameters, the binary, its compiled
kernels, the seed, **the ligand itself** and **the composition of the batch**
are the same ones. Re-prepare the ligand (another SMILES, another pH, another
tautomer) and the binary runs again: the old poses are not an answer about a
different molecule.

Why the batch is bounded: the binary parses **every** ligand of the directory
into memory before docking anything (and each parsed model carries the
receptor), so the **host** RAM grows with the size of the batch. The GPU memory
does not: it releases the per-ligand buffers as it goes. If you are on a
machine with little RAM, lower `--gpu-batch-size` or set `--gpu-mem-limit`;
where GNU time is available molechestra measures the real peak of each
invocation and tells you, with numbers, when it shrinks the next one — and
where it is not, it tells you that it cannot measure it, instead of giving you
somebody else's number.

**What you have to know before you use it** (F929): inside one invocation the
ligands **share the random stream** (the binary seeds a single generator before
the loop), so the pose of a ligand docked in a batch is not bit-identical to
the pose of that same ligand docked alone with the same `--seed`. It is the
same search with another draw. How big is that draw? It was measured **on one
system and one ligand**: 1OWE (22 heavy atoms, top-1 pose), changing only the
seed, n = 12, ±0.02 kcal/mol. **Nobody has measured it on a library**, and a
ligand of 100 atoms and 30 torsions has far more room to land somewhere else,
so treat that number as an order of magnitude and not as a guarantee. And
"reproduces with the same batch composition" is not a promise either: the
order the binary reads the directory in is the one the C++ standard leaves
unspecified, so the same set of ligands can be consumed in another order.
What molechestra does is **record** what it handed over — the manifest of every
batch (`screen/seed<N>/batch<k>/manifest.json`), plus `batched` per run — so
that a result can be attributed. That is why the flag is opt-in.

**If a ligand cannot go into the batch** (over the limits of the compiled
kernel, with a ring the engine cannot read, or too big for the shared box),
molechestra says so for the whole library **before** running anything and
leaves those ligands out of the grouped pass. They are not lost: the `dock`
stage runs each of them on its own and fails there with the real reason, so
with `--continue-on-error` the rest of the screening goes on.

**What it refuses to group.** All the ligands of a batch go to the binary with
a single `--receptor`, one centre and one box, so systems with different
centres, different boxes, a different receptor (by md5) or more than one
candidate box (`--pockets 2`) abort with instructions instead of being docked
somewhere else. The usual cause of different boxes is leaving the box to be
derived from the size of each ligand: fix it for everybody with `--box X,Y,Z`.
It also refuses the matrix of N proteins × M substrates
(`--proteins-file`/`--proteins-dir`): every protein is a different receptor and
one invocation takes a single `--receptor`, so run one `batch --gpu-screen`
per protein, or drop the flag.

**A ligand the binary did not answer for is not lost**: it gets no entry, a
WARNING names it, and the `dock` stage runs it on its own — which is where the
real reason comes out.

For such a ligand, `--dock-engine vina-cpu` (the default). The other option,
preparing the ligand with the ring **rigid** (`mk_prepare_ligand.py
--rigid_macrocycles`), **is not equivalent**: it freezes the ring in the single
conformer ETKDG generated, so the result hangs on that conformation and **is
not comparable** with poses obtained with a flexible ring (if it really is a
macrocycle, the right thing to do is dock an *ensemble* of conformers). That is
why molechestra does not do it on its own, and why today there is no flag to ask for
it either: you would have to prepare `lig.pdbqt` by hand, and the next run
regenerates it.

**Reproducibility.** `--seed` works and determines the run **on the same
machine**, just as on CPU (and with the same caveat across different machines:
§4.5): it is measured (n = 12 runs with the same seed, −8.628 ± 0.000 kcal/mol
and RMSD 0.000 ± 0.000 Å between the top-1 poses; read below where those three
decimals come from). The effective engine, its parameters and the md5 of the
binary are left in `state.json`, and the engine is also in `dock_energies.json`
for the methods section. The exact command is left in
`<work>/scripts/dock_gpu_*.sh`.

**The upstream binary's affinity comes with ONE decimal (F193), and this
manual's numbers do not.** AutoDock-Vina-GPU 2.1 writes the pdbqt's `REMARK
VINA RESULT` with `setprecision(1)` (`main/main.cpp`, function
`vina_remark()`), against the three decimals of Vina CPU 1.2.7. If you compiled
the binary as it comes, **every affinity you are going to see has one
decimal**: the spread between runs (`score_spread` in `dock_energies.json`) can
only come out as 0.0 or 0.1, so the `CONVERGE` verdict against the 0.5 kcal/mol
threshold is met almost by construction and measures nothing finer than that.
molechestra warns you when it detects that single decimal, but it cannot recover the
precision: the engine loses it when printing.

The three-decimal numbers this manual and `PROJECT.md` cite (−8.628 ± 0.000
kcal/mol, spreads of 0.012–0.022, ΔE of 0.010) **do not come from that
binary**: they were measured with a local copy of the source with **a single
change** with respect to upstream, `main/main.cpp:142`, `setprecision(1)` →
`setprecision(3)` inside `vina_remark()` (it is the output format, not the
calculation). molechestra **neither distributes nor recommends that patch**, and
with the unpatched binary those measurements can be neither reproduced nor
repeated: they would need the same change in your copy of the source and a new
measurement.

**One GPU docking at a time per GPU: molechestra queues them (F194, F292).** The
binary can die with `Err-6:CL_OUT_OF_HOST_MEMORY`, right after printing the
seed and **before computing anything** (no pdbqt written). On an RTX 5080 this
happens whenever two or more invocations start at the same time on the same
GPU: of k simultaneous starts exactly one survives (measured with k = 2, 3 and
4), and a single invocation takes about 11 GB of the card's 16 GB with
`--gpu-thread` 2000 or 8000 alike.

So every invocation of the binary takes an **exclusive lock on one file per
GPU**, `/tmp/mdprep-vinagpu-gpu<N>.lock` (`<N>` is the first entry of
`CUDA_VISIBLE_DEVICES`, or 0: the binary always uses the first visible
device). Every molechestra process of the machine, of any user, sees it: you can
launch `dock`, `crossdock` or `pool` with `--dock-engine vina-gpu` from several
shells or jobs on the same card and they wait for their turn instead of
killing each other. Measured with 3 launched together, 10 rounds: 0 failures in
30, and the same total time as running them one after another. When a run has
to wait the log says so (INFO, with how long it waited). Two variables tune it:

| variable | default | what for |
|---|---|---|
| `MOLECHESTRA_GPU_LOCK_DIR` | `/tmp` | where the lock files live; change it only if your `/tmp` is private per job (some clusters) — every process that shares the GPU must use the same folder |
| `MOLECHESTRA_GPU_LOCK_TIMEOUT` | `3600` (s) | how long to wait for the turn before aborting; a guard against a hung process holding the GPU, not a scheduling knob. The message gives the lock path and `fuser -v <lock>` to find the holder |

The lock only protects molechestra from molechestra: the binary launched by hand, or
another program on the same card, does not know about it. Sequential
invocations did not fail on the RTX 5080 (0 in 63), but on another machine the
same error appeared 3 times in 19 invocations that were not deliberately
concurrent, and nobody knows whether those overlapped. That is what the retry
below is for.

Because the run carries a **fixed seed** and the binary died before starting
the search, molechestra **retries that one error**, up to 3 attempts in all with a
10 s pause: the retry runs the very same command with the very same seed, so
it is the same run, not another sample, and it does not inflate the n of the
convergence measurement. It is not silent — every retry is a WARNING naming
F194 — and it applies **only** to that exact error and **only** when nothing
was written. Any other failure (a missing library, a box over the limit, a
ligand the engine cannot read) still fails at the first attempt, as before; if
the attempts run out, the stage fails and the message names F194 and points at
`--dock-engine vina-cpu` and the persisted `.sh`. The pause happens with the
GPU released, so other queued dockings can use it meanwhile. Every retry is in
the record:
`dock_energies.json` carries `runs_attempts` (attempts of the binary per
achieved run, 1 = no retry), and `dock_candidates.json` carries the same per
run in `run_records`.

**`Err-1001:CL_PLATFORM_NOT_FOUND_KHR` (F290).** The binary found no OpenCL
platform at all; the GPU is not the problem. Inside the conda env the binary
loads conda's OpenCL loader, which only looks in
`$CONDA_PREFIX/etc/OpenCL/vendors`; that folder should hold a link
`ocl-icd-system` → `/etc/OpenCL/vendors`. If it is missing, create it
(`ln -s /etc/OpenCL/vendors $CONDA_PREFIX/etc/OpenCL/vendors/ocl-icd-system`)
or `export OCL_ICD_VENDORS=/etc/OpenCL/vendors` before running molechestra. The
error message of the stage says the same, and **`molechestra doctor` checks it
before you run anything**: if a Vina-GPU binary is configured, it asks the very
OpenCL loader the binary will use how many platforms it sees, and prints
`[!!]` with the exact fix when the answer is none (with no binary configured it
says nothing: the engine is optional). The tool table of `doctor` also finds
the binary through `MOLECHESTRA_VINA_GPU`, not only in the `PATH`.

A run that fails for good is still not re-sampled, so with `--dock-runs ≥ 2`
it does not bring the stage down but it **lowers the n** of the convergence
measurement: `dock_energies.json` carries `runs_ok`, `runs_failed` and
`runs_failures` (run, seed and message of each failure) next to `params.runs`,
which is what you asked for. The n that counts for reporting is `runs_ok`.

### Flexible side chains (`--flex-residues`) — opt-in

By default the receptor is **completely rigid**. `--flex-residues "A:45,B:23"`
lets Vina sample those side chains together with the ligand, and the
conformation of the chosen pose **travels to the complex that goes into MD**.

```bash
molechestra recprep -o SYS --flex-residues "A:211,B:211"
molechestra dock    -o SYS --flex-residues "A:211,B:211"
# placepose / assemble / tleap as usual
```

**It is not a free comparison, and you have to say so in methods.** The
rigid/flexible receptor pair is written by **Meeko**
(`mk_prepare_receptor.py -f`), not by `obabel -xr`. So a run with
`--flex-residues` differs from the default one in **two** things at once: the
side chains move **and** the receptor was prepared by another tool (Meeko
perceives residues from chemical templates and assigns Gasteiger charges). A
difference in score cannot be put down to "flexibility" alone. molechestra warns
about it in both stages and records it in `dock_energies.json`
(`flex_residues`, `flex_receptor_tool`).

**What it does not take.** `--dock-engine vina-gpu`: the binary has no option
for flexible residues, and it aborts before preparing anything. And if Meeko
cannot read your receptor — the usual case is the cofactor, the metals or the
waters of `--dock-waters`, which it has no template for (measured in F102 with
NADPH and FAD) — the stage **aborts with the reason** instead of docking
against a receptor without the cofactor. The way out is `--flex-templates
<file.json|RESNAME:file.sdf>`, which goes straight to `--add_templates`.

**A side chain that tleap bonds to something cannot be flexible.** If the
residue takes part in a bond tleap *declares* (`bonds.json`: a disulfide, a
bonded metal site, a covalent cofactor) or coordinates a metal site of
`metal_sites.json` — **the MCPB ones included**, which at `recprep` time have
left no bond behind yet because `param` writes them two stages later — the
stage aborts and names it. tleap builds those bonds over whatever coordinates arrive: if
Vina turned the side chain, the bond comes out **stretched** and nothing says
so (it is the mechanism of F56, the other way round). The docking does not
know the bond is there, so it cannot respect it.

**How it comes back.** Vina writes the flexible residues inside each pose,
between `BEGIN_RES` and `END_RES`. molechestra splits that file: `dock_out.pdbqt` is
left with the ligand only (so nothing downstream changes) and the side chains
go to `flex_sidechains.json`, one conformation per pose. `assemble` applies the
one of the **chosen** pose when it builds `complex.pdb` (the file
`protein_amber.pdb` is NOT touched: it keeps the crystal rotamer, which is what
`placepose` and `crossdock` go on reading) and says how far each side chain
moved; above 2 Å it warns that it is no longer a rotamer tweak. It works
cleanly because the complex carries **heavy atoms only**: tleap rebuilds the H
of the moved side chain in its new geometry instead of dragging them from the
crystal one.

The stage **aborts** if an atom of the moved side chain is not in the protein,
if the pose brings back **fewer** atoms than the side chain (half of it moved
leaves stretched bonds that the 2.5 Å check of `validate` does not see), or if
an anchor atom (N/CA/C/O/CB) moved. It also measures the shortest contact
between the moved side chain and the rest of the protein, and aborts below
2.0 Å unless you pass `--allow-clashes`; a kept water the side chain displaced
is dropped the same way the ligand's are (F58).

**What is NOT re-checked: the protonation.** `pdb2pqr` chose the His tautomer
(HID/HIE/HIP) and the state of Cys/Tyr/Lys on the crystal rotamer, back in
`protonate`. Vina can turn chi2 of a His (the ring is not symmetric: ND1 and
CD2 swap places in a 180 degree turn) and `assemble` applies that rotamer;
tleap rebuilds the H from the residue **name**, so the system stays coherent,
but the tautomer choice no longer matches the hydrogen-bond network of the
moved site and **nobody re-evaluates it**. With a flexible His/Asn/Gln/Cys,
look at it by hand (or fix the state with `--res-state`).

**Thresholds.** 0.1 A is the round-trip error of the PDBQT (three decimals)
with a wide margin, not a physical threshold; 2.0 A is a **chosen** number
(roughly the displacement a chi1 rotation gives at CG) and only decides a
WARNING.

### Several different ligands at once (`--extra-ligand`) — opt-in

`--extra-ligand "CCO:ETH"` (repeatable) docks **another different molecule at
the same time** as `--smiles`, in the same box, competing for it and seeing the
other one. Each one needs its own resname, because each ends up as a different
residue of the complex with its own parameters.

```bash
molechestra all -o SYS --structure 5G6R.cif --smiles "<main>" \
    --extra-ligand "CCO:ETH" --extra-ligand "CC(=O)O:AC"
```

**It is not any of the three things that already existed:** `--n-lig-copies`
puts N copies of the **same** ligand, one per equivalent site, and does not
dock them; `pool` and `crossdock` are **separate** runs. Here there are two or
more different molecules inside one and the same box.

**Vina scores the SET, not each ligand.** There is one `REMARK VINA RESULT` per
pose and it is the affinity of the whole set: Vina does not decompose it per
ligand and **molechestra does not invent the decomposition**. In the same way, pose
#k is pose #k **of the set**: `placepose` chooses one pose and every ligand
travels in that same pose. Choosing separately would assemble a complex out of
two different searches.

Each ligand gets its own files: `lig_<RESNAME>.sdf/.pdbqt`,
`<RESNAME>.mol2/.frcmod/.lib` (its own parameters, same force field and same
charge level as the main one, with the formal charge of its SMILES),
`dock_out_<RESNAME>.pdbqt` and `<RESNAME>_pose.pdb`. tleap loads all of them
and `validate` demands exactly one residue of each in the topology. The
parameter library serves them exactly as it serves the main ligand: its key is
`RESNAME-InChIKey-charge-forcefield`, so the same molecule is not
parameterised twice across systems.

**Choosing the pose by the reactive distance of another ligand of the set.**
`--extra-lig-reactive "ETH@C1"` (repeatable) declares the reactive atom of one
of the extra ligands. Its productive distance to the cofactor is measured for
every pose and recorded in `pose_table.json`. If the main ligand declares no
`--lig-reactive` and exactly one extra ligand declares one, **that** distance
is the criterion of `--select-by distance` (the typical case: the substrate
went in with `--extra-ligand` and `--smiles` is a cosubstrate). With more than
one candidate molechestra aborts instead of combining distances.

**In `analyze`.** The extra ligands are ligands, not het groups of the
crystal: each one gets its own RMSD series (`ligando_<RESNAME>`, and
`ligando_sitio_<RESNAME>` in the frame of the site), its own clustering of
binding modes, and the binding site is detected around the **whole** set.
`analyze` learns the set from `state.json`, so the flag does not have to be
repeated.

**Which ligand is measured: you say it, molechestra does not guess
(`--analyze-ligand`).** Four of the analyses measure ONE molecule -
`contacts`, `hbonds`, the reactive distance (`dist`) and `mmgbsa` - and with
two ligands in the same pocket there is nothing to deduce. So:

```bash
# that molecule is the analyte; the other one stays in the system
molechestra analyze -o SYS --analyze-ligand LIG

# each ligand on its own: one series of contacts, hydrogen bonds, reactive
# distance and MM/GBSA per ligand
molechestra analyze -o SYS --analyze-ligand each
```

With more than one ligand and no choice, `analyze` **aborts** and lists the
resnames and the options. It does not ask at a prompt: molechestra is not
interactive, so "asking" is stopping and saying which flag to pass. The
analyses that already give one series per ligand (`rmsd`, `rmsf`, `pca`,
`cluster`) never ask, and neither do the ones whose residues are already
written out: `--reactive-pair 'NDP@C4N:ETH@C1'` names the atoms, and
`--mmgbsa-extra-ligand ligand` declares the analyte to be the whole set.

With `each`, **the main ligand keeps the names of a single-ligand run** and
every other ligand carries its resname, so an old run does not change and no
series of the set can be read as the main ligand's:

| measurement | main ligand | another ligand of the set |
|---|---|---|
| contacts | `rep1_contacts_res.dat` | `rep1_contacts_res_ETH.dat` |
| hydrogen bonds | `hb_lig_don`, `rep1_hb_lig_don.dat` | `hb_lig_don_ETH`, `rep1_hb_lig_don_ETH.dat` |
| reactive distance | `d_C4N_C1` | `d_C4N_C2_ETH` |
| MM/GBSA | `analysis/mmgbsa/` | `analysis/mmgbsa_ETH/` |

Two things that are **declared and not invented**. First, the environment of
the contacts and of the hydrogen bonds stays the protein plus the cofactor:
the other ligands of the set are not added to it, so the **definition** is the
one of a single-ligand run. The **value** is not comparable with one - the
other ligand occupies part of the site, so a contact or an occupancy can drop
because it is in the way and not because the pose moved; the contact between
two ligands of the set is asked for by naming the atoms (`--reactive-pair` for
the distance, `--nac-triplet` for the angle: a declared geometric criterion,
not an H-bond search). `analyze` says this in the log. Second, the reactive
atom of a ligand that is not the main one has to be given with
`--extra-lig-reactive 'ETH@C1'` (the same flag `placepose` reads, and
`analyze` also takes it from `state.json` if it is not repeated). Without it
that ligand has no reactive distance, and the log says so with the flag that
is missing.

**Leaving one out: `--exclude-ligand ETH`.** That ligand is not what the run
is about: it stops defining the binding site and it cannot be the analyte (no
contacts, hydrogen bonds, reactive distance or MM/GBSA of its own). It is
**not** deleted: it stays in the prmtop, in the box, in the trajectory and, in
the MM/GBSA, in the **receptor**, because it is physically there - and that is
exactly why it **keeps its own RMSD (`ligando_ETH`) and its own clustering**.
Those series are what say whether it stayed where it was put, and the MM/GBSA
warning sends you to them before you quote that dG. `summary.json` records it
in `topology.excluded_ligands` and `SUMMARY.md` says it in the header.

`--exclude-ligand` is a choice of **measurement and nothing else**: it does
not change the MD. Until 2026-11-27 the same flag also freed that ligand from
the positional restraints, and that was wrong - a decision about what you
look at must not change the ensemble you sample. The two are now separate
flags.

**Letting one move freely: `--unrestrained-ligand ETH`.** This one **changes
the physics**. `md-inputs` leaves that ligand out of the positional restraint
mask (`restraintmask='!:WAT,<cation>,<anion>,ETH'`), so during minimisation,
heating and the whole equilibration that molecule **moves freely while the
rest of the solute is held in place**. With the defaults that is about half a
nanosecond of loose molecule: 100 ps of heating plus the four restrained
equilibration stages.

Be clear about what that buys and what it costs. The pocket **does not relax
with it**: the protein is restrained, so there is no induced fit here - it is
the docking's rigid-receptor approximation, prolonged, with the ligand free to
move inside a pocket that cannot adapt. And **it can leave the binding site**,
with nothing to hold it back. How far a free molecule travels while everything
else is held is measured in this codebase: in the 1CA2 control of F383 an
unrestrained water went **from 2.087 Å to 6.4 / 4.3 / 3.07 Å** from the Zn
during the second equilibration stage, in all three replicas, with the solute
still at 2 kcal/mol Å². (That is losing a coordination, not leaving a site —
the distinction matters, see the site check in §8.)

**Where it ended up is measured before the production.** `run_replicas.sh`
runs minimisation, heating, equilibration and production in one go, so with
this flag it **gates** each production: after the last equilibration stage of
a replica it compares the contacts of that ligand in the starting geometry
with those in `rep*/eqN.rst` (the site-check criterion of §8) and, if it left
or could not be measured, it does **not** run the production of that replica;
the others carry on and the script exits with 17. The log and
`rep*/site_gate.json` say what was measured, the value, the threshold and what
to do (see "The site gate" in §8). `--no-site-gate` here, or
`SKIP_SITE_GATE=1` in the environment of the script, turns the gate off on
purpose. Independently of the gate, the site check of every ligand leaves its
verdict in `site_check.json` and at the top of `SUMMARY.md`
(`molechestra site-check -o <system>` gives it without waiting for the production).

Two things still worth knowing: the check is about the end of the
equilibration, not about the production — a ligand can also leave later — and
the RMSD series `analyze` writes (`ligando_ETH`) only covers the production,
so it shows the equilibration drift only with the **default** `--ref`
(`mini3.rst`, before heating): with `--ref first` the reference is the first
production frame, and a ligand that already left looks small and steady.

The flag frees **every copy** of that resname (with `--n-lig-copies 4`, all
four), and it does not touch `--restraint`/`--restraints-file`. molechestra checks
the resname against the prmtop and aborts if there is no such residue (a mask
that frees nothing while the log says it freed something would be worse than
no flag). It is opt-in and said out loud; without the flag every solute is
restrained, as always. `methods` declares it in the Methods text, so what gets
published is the protocol that ran.

The two flags are independent and can be combined: `--exclude-ligand ETH
--unrestrained-ligand ETH` is what the single old flag used to do.

**In `md-inputs` there is nothing else to declare:** the equilibration
restraint is written by exclusion (`restraintmask='!:WAT,<cation>,<anion>'`)
and `ntwprt` cuts at the first solvent residue, so every ligand of the set is
restrained and stays in the trajectory - unless `--unrestrained-ligand` says
otherwise.

**Neither choice has to be repeated.** `--exclude-ligand` is recorded in
`state.json` (in `meta`, not in the identity of a stage), so an `analyze` run
months later measures what the run was set up to measure without the flag
being passed again - and re-deciding it does not re-run `md-inputs`. Whoever
passes it on the console wins and the new value is the one that is kept, so
two `analyze` runs in a row never measure differently by accident; to put
every ligand back into the measurement, `--exclude-ligand none`.
`--unrestrained-ligand` travels the usual way, in the arguments of
`md-inputs`, because it does change the `.in` files.

**Re-entering a run prepared before the split.** Those runs recorded
`--exclude-ligand` in the `md-inputs` entry of `state.json`, where it stood
for both jobs at once. When molechestra reads such a state it migrates **both**
halves - the restraints to `--unrestrained-ligand`, the measurement to
`meta.excluded_ligands` - and says so in a warning. Re-entering (`--from
md-inputs`, `molechestra md-inputs -o SYS`) therefore writes **the same** `.in`
files the run was made with, and `analyze` goes on leaving out what it was
leaving out. Nothing is lost and nothing changes by itself.

**MM/GBSA: a declared decision.** With more than one ligand in the site there
is no published way of splitting the dG per molecule, and molechestra does not
invent one. `--mmgbsa-extra-ligand receptor` (the default) leaves the other
ligands of the set on the **receptor** side: the analyte is the molecule of
`--smiles`. Careful — that is **not** the dG of a single-ligand run of the same
protein: the receptor is a different receptor, the ligand-ligand interaction
enters the dG and the desolvation is another one (measured on the toy system of
2026-11-24: −3,1 vs −10,2 kcal/mol between the two treatments).
`--mmgbsa-extra-ligand ligand` makes the analyte the **whole set**: the dG is
that of the set binding together, not that of either molecule on its own.
Whichever is used goes into `analysis/mmgbsa/params.json`, and changing it
recomputes instead of reusing the cache. In `receptor` mode, look at the RMSD
of the extra ligand first: it is part of the receptor, so if it leaves the site
during the MD the receptor stops being the same from frame to frame and the dG
mixes two states.

With `--analyze-ligand each` there is **one MM/GBSA per ligand**
(`analysis/mmgbsa/`, `analysis/mmgbsa_ETH/`), each with the OTHER ligands of
the set in its own receptor. They are the dG of two different analytes, not
the two halves of one dG: there is no published decomposition of the energy of
a co-docked set per molecule. And they are **not comparable with each other**
either: each one has a different receptor (the one holding the other ligand),
so their difference is not a selectivity and their order is not an affinity
ranking. What a dG can be set beside is the dG of the **same** analyte in
another run of the same set with the same protocol. Which molecule each one is of goes into its
`params.json` (it is part of the cache key) and into the title of its table in
the report. `--analyze-ligand each` together with `--mmgbsa-extra-ligand
ligand` aborts: one asks for a dG per molecule and the other for the dG of the
set as a single analyte.

Two more things worth knowing: with a set, the site is detected around **all**
of it, so `ligando_sitio` is not directly comparable with that of a
single-ligand run of the same protein; and `--extra-lig-reactive` with an
integer index is refused when that ligand's parameters were reused from the
library (the stored atom order is the one of the entry, not of this SMILES) —
pass the atom name of its `.lib` instead.

**`--extra-ligand` and `--flex-residues` do not go together** in the same run: both read the pdbqt Vina writes, and where the flexible-residue blocks land relative to the second ligand was not measured. molechestra aborts instead of splitting it by guesswork.

**What it does not take yet:** `--dock-engine vina-gpu` (the binary docks one
ligand at a time) and `--n-lig-copies > 1` together with `--extra-ligand`
(there is no measured way of saying where the other ligands of the set go in
each equivalent site). Both abort with the reason. The resname of an extra
ligand cannot be one AMBER already uses nor one the solute cut reads as
solvent (`WAT`, `SOL`, `T3P`, `IOD`, the ions…): with one of those the ligand
would be left out of the trajectory and out of the masks.

### Ligand and pose

| Option | Default | What it does |
|--------|---------|--------------|
| `--charge` | from the SMILES | Formal charge. It only confirms: if it does not match the SMILES, it aborts (another species = another SMILES) |
| `--resname` | `LIG` | Ligand resname. A name AMBER or molechestra already reads as something else (water such as `WAT`/`SOL`/`HOH`, a box or crystal ion, an amino acid) is rejected: that ligand would be cut out of the trajectory and of the masks |
| `--ff-ligand` | `gaff2` | Force field of the ligand and the cofactor (`gaff2` / `gaff`) |
| `--am1bcc` | — | AM1-BCC charges instead of RESP HF/6-31G(d) (ligand, cofactor and modified residues) |
| `--charge-model` | `abcg2` | Semiempirical variant: the one for `--am1bcc` and the fallback one (`abcg2` / `bcc`) |
| `--resp-geometry` | `none` | Geometry for the RESP ESP (`none` / `h-only` / `full`) |
| `--gaff2` / `--gaff` | — | Historical shortcuts for `--ff-ligand` |
| `--n-lig-copies` | `1` | Copies of the ligand |
| `--select-by` | distance | Pose criterion |
| `--lig-reactive` | — | Reactive atom of the ligand |
| `--extra-lig-reactive` | — | Repeatable: reactive atom of an extra ligand (`ETH@C1`). It can be the criterion of `--select-by distance`, and in `analyze` it is what gives that ligand a reactive distance |
| `--exclude-ligand` | — | Repeatable (`none` = no ligand at all): leave this ligand of the set OUT of what is **measured** (`analyze`); recorded in `state.json`, so it does not have to be repeated. It is **not** deleted and the MD does not change: it stays in the prmtop, in the box, in the trajectory and in the receptor of the MM/GBSA, and it keeps its RMSD and its clustering. See "Several different ligands at once" |
| `--unrestrained-ligand` | — | Repeatable, **changes the physics**: `md-inputs` leaves this ligand of the set out of the positional restraint mask, so it **moves freely** during minimisation, heating and equilibration while the rest of the solute is held — inside a pocket that does not relax with it, and it can leave the site. Frees every copy of the resname; does not touch `--restraint`. Checked against the prmtop. See "Several different ligands at once" |
| `--use-pose` | — | Use pose N, without asking |
| `--review-pose` | — | Choose the pose interactively |

### Protonation and solvation

| Option | Default | What it does |
|--------|---------|--------------|
| `--ph` | `7.4` | pH at which PROPKA titrates |
| `--titration` | `propka` | `propka` (computes pKa) or `none` (standard states, ignores the pH) |
| `--res-state` | — | Force residues: `'A:45=HIP,A:200=ASH,B:12=LYN'`. Beats PROPKA |
| `--his-default` | `HIE` | What a His with no clear ring H falls back to |
| `--ss-cutoff` | `2.5` | SG–SG distance (Å) that counts as a disulfide |
| `--pdb2pqr-extra` | — | Raw flags for `pdb2pqr30` |
| `--review-his` | — | Review the His by hand (needs a terminal) |
| `--his-override` | — | Alias of `--res-state`, His only |
| `--protein-ff` | `ff14SB` | Force field |
| `--water` | `tip3p` | Water model: `tip3p`, `spce`, `tip4pew`, `opc`, `opc3`. Each one brings its own box and its own ion set; one outside the list aborts |
| `--hmr` | — | Repartition H masses so you can integrate at 4 fs |
| `--buffer` | `10` | Box buffer (Å) |
| `--box-shape` | `oct` | Truncated octahedron or box |
| `--salt-mM` | `150` | Background salt (mM), on top of neutralising. `0` = neutralise only |
| `--salt-cation` | `Na+` | Cation of the salt (e.g. `K+`) |
| `--salt-anion` | `Cl-` | Anion of the salt |
| `--on-gaps` | `warn` | What to do with chain gaps |

**`--water` and `--protein-ff` go together.** `ff19SB` was trained and
validated with **OPC** water, not with TIP3P: if you combine them any other
way, molechestra warns you (it still runs, but you have to justify it in the
methods). With TIP3P, SPC/E and TIP4P-Ew the salt carries the Joung-Cheatham
ions for that water. With OPC and OPC3 it carries the Li/Merz 12-6 ones fitted
for that water (`frcmod.ionslm_126_opc` and `_opc3`; Sengupta et al. 2021, *J.
Chem. Inf. Model.* 61, 869), which is what `leaprc.water.opc` itself loads:
Joung-Cheatham has no set for OPC. If there are metals, the salt carries the
same Li/Merz set as they do (the one from `--ion-model`), so that every ion
uses a single scheme.

**The buffer and the periodic image.** `validate` measures the separation
between the solute and its periodic image on the coordinates tleap wrote (it
rotates the solute when it solvates, so complex.pdb does not give that number)
and reports it in `validation.json`; if it warns you, raise `--buffer`. In
5G6R holo with `--buffer 10` it is 25.9 Å (ANALISIS F672).

Valid states for `--res-state`: `HID`/`HIE`/`HIP` (His), `ASP`/`ASH`,
`GLU`/`GLH`, `LYS`/`LYN`, `CYS`/`CYM`/`CYX`. If an override **is not applied**
(the residue does not exist, or the state does not correspond to that residue),
it is reported in the log instead of being ignored silently.

When you change the salt, the restraint mask of `mini*/heat/eq` and the
`validate` count follow on their own; otherwise the new ions would stay frozen.

**What salt the system really has.** `tleap` places N = round(salt_mM ×
waters / 55500) pairs, each replacing two waters, so the salt achieved differs
from the one requested by the rounding to whole pairs (up to half a pair, one
pair being 55500 / waters mM) plus the waters the ions replaced, which adds
about 2 × salt_mM² / 55500 mM (e.g. 150.10 mM for 150 in 25 143 waters). `validate` always prints the salt
achieved and warns, giving both numbers and the one to report, only when the
pairs are **not** the ones that rule gives (with or without `--membrane`,
which follows the same rule), or when no pair fits at all. A membrane built by
an molechestra older than F569 still trips that warning: its salt was placed by
packmol-memgen with the counterions counted inside the concentration; run
`tleap` again.

### Post-MD analysis

| Option | Default | What it does |
|--------|---------|--------------|
| `--analyses` | `all` | `rmsd,rmsf,pca,cluster,dist,hbonds,contacts` or `all`. **`mmgbsa` and `natcontacts` stay out of `all`**: you ask for them by name |
| `--traj` | `rep*/md.nc` | Trajectories to analyse |
| `--analysis-dir` | `<output>/analysis` | Where to leave the results |
| `--stride` | `1` | Use 1 of every N frames, over the whole replica |
| `--start-frame` / `--stop-frame` | `1` / `last` | Frame window, counted over the whole replica (not per chunk). It is baked into the stripped trajectory |
| `--ref` | `mini3.rst` | RMSD reference (`first` = first frame) |
| `--keep-water` | — | Keep the solvent: `all`, or `N` = the N molecules closest to the solute (cpptraj `closest`, different molecules each frame). By default the water and the box ions are stripped |
| `--keep-water-mask` | the whole solute | What the `N` closest waters are closest to (`:LIG`) |
| `--autoimage-anchor` | `auto` | Region the `autoimage` centres on. `auto`: cpptraj's for a soluble single-chain system, a measured residue for a dimer or a membrane. Also `none` or a mask |
| `--autoimage-mode` | cpptraj's (`bydist`) | `bydist` or `byvec` (the manual suggests it for condensed systems) |
| `--autoimage-moveanchor` | — | Move the anchor point to the previous fixed molecule |
| `--fit-mask` | `backbone` | Atoms of **every** fit (RMSD of the receptor and of the site, RMSF, PCA, clustering) |
| `--rmsf-mask` / `--pca-mask` | `ca` / `ca` | Atoms of `atomicfluct` and of the covariance matrix |
| `--rmsd-atoms` | `heavy` | Atoms of the RMSD without fitting (ligand, cofactor, complex) |
| `--contact-atoms` | `heavy` | Atoms that count as a contact (changing it changes the definition of contact) |
| `--no-fit-mass` | — | Do not mass-weight the fits. **It changes the numbers** |
| `--rmsd-ref` | `start` | What the `rmsd` analysis is measured against: `start`, `average`, `first` or `previous` |
| `--extra-ref` | — | An external structure (a crystal) as one more RMSD series, with `--extra-ref-parm` and `--extra-ref-mask` |
| `--lig-resname` / `--cof-resname` | from the pipeline | Resnames in the topology |
| `--reactive-pair` | — | `'FAD@N5:LIG@C7'` |
| `--nac-cutoff` | `4.0` | Threshold (Å) for productive geometry |
| `--site-radius` | `5.0` | Radius (Å) with which the binding site is detected |
| `--site-residues` | auto | Site residues by hand (`'12-20,45'`) |
| `--nc-groups` | — | Residues for `natcontacts`: `'1-76'` (within the group) or `'1-10/60-76'` (between two). Giving it adds the analysis |
| `--nc-distance` | mandatory | Contact cutoff (Å) between heavy atoms for `natcontacts` |
| `--nc-resoffset` | cpptraj's | Ignore residue pairs N or fewer positions apart in the sequence |
| `--bootstrap` | `10000` | Resamplings of the bootstrap across replicas |
| `--igb` | `2` | GB model of the MM/GBSA (1, 2, 5, 7, 8). The radii follow on their own |
| `--saltcon` | `0.150` | Salt for the MM/GBSA (M) |
| `--mmgbsa-interval` | `1` | Use 1 of every N frames in the MM/GBSA |
| `--mmgbsa-decomp` | — | Decompose the energy per residue |
| `--analyze-ligand` | mandatory with more than one ligand | Which ligand of the set the analyses that measure ONE molecule are about (`contacts`, `hbonds`, `dist`, `mmgbsa`): a resname, or `each` for one series per ligand. With several ligands and no choice, `analyze` aborts instead of picking one |
| `--mmgbsa-extra-ligand` | `receptor` | `--extra-ligand`: on which side of the dG the rest of the set goes (`receptor` / `ligand`) |
| `--no-html` | — | Do not write `analysis/report.html` |
| `--clusters` | `5` | How many clusters to ask for (`hieragglo`: stop when that many are left; `kmeans`: how many are built). `dbscan` and `dpeaks` find the number on their own and do **not** take it |
| `--sieve` | `10` | Cluster with 1 of every N frames; `0` = every frame |
| `--cluster-backbone` | — | Cluster the backbone as well |
| `--cluster-algorithm` | `hieragglo` | `hieragglo`, `kmeans`, `dbscan` or `dpeaks` (see "Choosing the clustering") |
| `--cluster-linkage` | `average` | `hieragglo`: `single`, `average` or `complete` |
| `--cluster-epsilon` | — | `hieragglo`: stop at that distance instead of `--clusters`. `dbscan`/`dpeaks`: **mandatory** |
| `--cluster-epsilonplot` | — | `hieragglo`: clusters vs epsilon, to choose where to cut |
| `--cluster-minpoints` | mandatory for `dbscan` | Minimum number of points that form a cluster |
| `--cluster-kdist` | — | `dbscan`: write the K-dist plot and cluster **nothing** |
| `--cluster-randompoint` / `--cluster-kseed` / `--cluster-maxit` | — / — / cpptraj's `100` | `kmeans`: random start, its seed, iteration cap |
| `--cluster-choosepoints` | — | `dpeaks`: `manual` or `auto`. Without it only the decision graph is written |
| `--cluster-distancecut` / `--cluster-densitycut` | — | `dpeaks` + `choosepoints manual`: the cut-offs read off that graph |
| `--cluster-noise` / `--cluster-gauss` | — | `dpeaks`: noise points, Gaussian density |
| `--cluster-metric` | `rms` | `rms`, `srmsd` (symmetry-corrected), `dme` or `qrmsd` |
| `--cluster-mass` | — | Mass-weight the RMSD |
| `--cluster-fit` | `auto` | `auto` (ligand without fitting, backbone with it), `fit` or `nofit` |
| `--cluster-mask` | heavy atoms of the ligand | cpptraj mask of the ligand clustering |
| `--cluster-bb-mask` | `ca` | `ca`, `backbone`, `heavy` or a cpptraj mask |
| `--cluster-include-h` | — | Cluster the ligand with its hydrogens |
| `--cluster-sieve-random` | — | Take the sieved frames at random |
| `--cluster-sieve-seed` | `42` | Seed of that random sieving (cpptraj's own is the wall-clock time) |
| `--cluster-sieve-restore` | cpptraj's | `closestcentroid`, `sievetocentroid` or `sievetoframe` |
| `--cluster-repsilon` | cpptraj's | Epsilon used to put the sieved frames back |
| `--cluster-bestrep` | cpptraj's | `cumulative`, `centroid` or `cumulative_nosieve` |
| `--cluster-savenreps` | `1` | Representatives written per cluster |
| `--cluster-pairwise-cache` | `mem` | `mem`, `disk` or `none` |
| `--cluster-silhouette` / `--cluster-pop-vs-time` / `--cluster-avgout` | — | Silhouette, population vs time, average structure per cluster |
| `--pca-modes` | `3` | Principal components to project |
| `--cpptraj` | `cpptraj.OMP` | cpptraj binary |

### `modes` and `redock`

| Option | Default | What it does |
|--------|---------|--------------|
| `--mode-cutoff` | `2.0` | RMSD (Å) below which two poses are the same mode |
| `--top-modes` | `3` | How many modes go into `run_modes.sh` |
| `--no-script` | — | Do not write `run_modes.sh` |
| `--redock-resname` | — | Resname of the co-crystallised ligand |
| `--redock-ref` | — | External reference pose (`.pdb` or `.sdf`) |
| `--redock-cutoff` | `2.0` | RMSD (Å) below which it is a hit |

### `crossdock`

| Option | Default | What it does |
|--------|---------|--------------|
| `--cross-structure` | — | One or more structures of the same protein with ANOTHER ligand (RCSB .cif) |
| `--cross-resname` | the one that falls in the box | Resname of the reference ligand |
| `--cross-smiles` | from `_chem_comp_bond` | SMILES of the ligand (with a single structure) |
| `--cross-cutoff` | `2.0` | RMSD (Å) below which it is a hit |

#### Cross-docking: the validation `redock` does not give

`redock` is *self-docking*: the receptor is in the conformation it adopted with
the very ligand being searched for, and getting it right says little.
Cross-docking takes **other** structures of the same protein, each with
**another** co-crystallised ligand, and checks whether your system's receptor —
which did not form around those ligands — lets their poses be found again:

```bash
molechestra crossdock -o systems/X --cross-structure 1C5T.cif 1C5S.cif 1G3B.cif
```

For each structure:
1. It superposes it by Cα (sequence alignment per chain, iterative fit that
   discards loops that moved).
2. It takes its ligand: the one that falls in the box of your docking, with no
   additives and no ions.
3. It docks it into **your** receptor with **your** protocol (the box, the
   preset and the seeds left in `dock_energies.json`).
4. It measures the RMSD with symmetry and without superposing against the
   crystallographic pose.

At the end it gives the **hit rate** (in pose 1 and in any pose), which is the
number that gets cited.

Verified with trypsin: 3PTB as the receptor against 7 complexes with different
inhibitors, **7/7 in pose 1** (0.73–1.97 Å).

Careful with the charge: bond orders come from the mmCIF dictionary and
amidines end up neutral. Vina has no electrostatic term and hardly cares; if
you want the charged form, `--cross-smiles`.

### `mcpb`

For a metal site with an MCPB.py input written by hand (§7.3). Inside the
pipeline you use `--metal-sites mcpb`, which takes the defaults.

| Option | Default | What it does |
|--------|---------|--------------|
| `--mcpb-input` | — | MCPB.py input (`.in`) |
| `--mcpb-steps` | `1,qm,2,3,4` | Steps to run; `qm` is the part Psi4 does |
| `--mcpb-no-opt` | — | Do not optimise the small model: Hessian at the crystal geometry (faster, less rigorous) |
| `--mcpb-procesos` | cores/6, up to 4 | Psi4 processes in parallel for the Hessian |
| `--mcpb-nucleos` | `--resp-cores`, or all but two | Total cores |
| `--mcpb-memoria` | `16 GB` | Memory per Psi4 process |
| `--mcpb-densidad` | `6` | Points/Å² of the Merz–Kollman grid |
| `--mcpb-stability-maxiter` | Psi4's `SOLVER_MAXITER` (100) | Iteration limit of the stability analysis of an open-shell SCF |
| `--mcpb-no-scf-aids` | — (aids on) | An SCF that does not converge stops without trying SOSCF, damping and level shift |

### `env`, `methods` and `bundle`

| Option | Default | What it does |
|--------|---------|--------------|
| `--env-dir` | `<output>/environment` | Where to leave the environment fingerprint |
| `--no-conda-export` | — | Do not export the conda environment (that is the slow part) |
| `--lang` | `en` | Language of the methods section (`en` or `es`) |
| `--methods-out` | `<output>/METHODS.<lang>.md` | Where to write it |
| `--bundle-dir` | `<output>/bundle_<system>` | Where to assemble the deposit |
| `--include-trajectories` | — | Include the trajectories as well |
| `--zip` | — | Compress the deposit |
| `--force` | — | Replace a previous deposit. It only deletes a folder that `bundle` itself made (it carries `.molechestra-bundle` or `CHECKSUMS.sha256`); it refuses the work dir, a folder that contains it, or one with its own `state.json` |

### `export`

| Option | Default | What it does |
|--------|---------|--------------|
| `--format` | (mandatory) | `openmm` or `gromacs` |
| `--export-dir` | `<output>/<format>` | Where to leave it |

### Dynamics

| Option | Default | What it does |
|--------|---------|--------------|
| `--prod-ns` | `50` | Nanoseconds of production |
| `--replicas` | `3` | Number of replicas |
| `--ntpr` / `--ntwr` / `--ntwx` / `--ntwe` | `1000` | Write frequencies in `md.in` |
| `--ntwprt` | `off` | `auto` = save only the solute in the trajectory (~10x less disk) |
| `--chunk-ns` | — | split the production into resumable chunks of N ns |
| `--add-ns` | — | `continue`: ns to ADD to each replica (rounded up to whole chunks) |
| `--rst` | — | `continue`: restart to carry on from, one per replica; with `--prmtop` it does not need an molechestra work dir |
| `--gamd` | — | also write `gamd.in` (Gaussian accelerated MD) |
| `--igamd` | `3` | what the boost is applied to (1 dihedral, 2 total, 3 both) |
| `--gamd-ie` / `--gamd-sigma0` | `1` / `6.0` | threshold and maximum deviation of the boost |
| `--gamd-cmd-ns` / `--gamd-eq-ns` | `2` / `8` | ns of prior cMD and of boost equilibration |
| `--slurm` | — | also write `submit.slurm` |
| `--slurm-partition` / `--slurm-time` / `--slurm-gres` / `--slurm-cpus` / `--slurm-account` | gpu / 24:00:00 / gpu:1 / 4 / — | `#SBATCH` headers |
| `--slurm-chain` | `0` | chain N jobs with `--dependency=afterany` |
| `--engine` | `pmemd.cuda` | Engine (`sander` for CPU) |
| `--mini1-engine` | `auto` | Engine for mini1 (for mini1-3 with `--membrane`): `auto` = CPU if `--engine` is a GPU one; `same`; or a binary |
| `--seeds` | `11111,22222,33333` | Seeds per replica |
| `--systems` | — | Folders to run, in series |

### Subcommands that are not stages

| Command | What for |
|---------|----------|
| `molechestra all` | Chains the eleven stages (`--from`/`--to` for a range) |
| `molechestra run` | Runs the dynamics |
| `molechestra analyze` | **Analyses the trajectories already run** (§8) |
| `molechestra site-check` | Was the ligand still in the site at the end of the equilibration? (§8; `analyze` runs it on its own) |
| `molechestra batch` | Several substrates from a `.smi` file; with `--proteins-file`/`--proteins-dir`, the proteins × substrates pool (§6) |
| `molechestra modes` | How many distinct binding modes the docking left |
| `molechestra redock` / `crossdock` | Validate the docking against the crystal ligand / against other structures |
| `molechestra export` | Take the prepared system to OpenMM or GROMACS |
| `molechestra mcpb` | Full MCPB.py with Psi4 on an input written by hand (§7.3) |
| `molechestra env` / `methods` / `bundle` | Environment, methods paragraph and data deposit (§9.5) |
| `molechestra gui` | Window for assembling and running a command without writing flags (§3) |
| `molechestra install` / `doctor` | Install / diagnose |
| `molechestra params` | The library |
| `molechestra pockets` | Cavities with fpocket |

---

## 11. When something goes wrong

### The protein has chain gaps

**Symptom:** `tleap: la proteina tiene N hueco(s) de cadena`, or `validate`
aborts with `enlace(s) covalente(s) IMPOSIBLE(S) ... (mas de 2.5 A)`.

**What is happening:** residues are missing from the crystal and tleap joins
the ends with an impossible covalent bond. That system **blows up during
heating**, and that is why `validate` does not let it through (escape hatch:
`--allow-stretched`).

**What to do:** the right thing is to model the missing loop: `--on-gaps model`
(§7.4) or with another tool. Failing that, `--on-gaps ter` treats the ends as
separate chains. It leaves two charged termini that the real protein does not
have, so it is acceptable only if the gap is far from the active site.
`--on-gaps abort` stops so that you decide.

### `validate` says a bond is strained by 10 kcal/mol or more

**Symptom:** `validate` aborts with `there are N bond(s) STRAINED by
10 kcal/mol or more: ALA197A@C - GLY198A@N (1.022 A against the 1.335 of the
force field, 47.9 kcal/mol)`.

**What is happening:** the bond is not impossible (that is the 2.5 Å check) and
no atom sits on top of another (that is the 0.7 Å one), but its length is far
from the equilibrium value **your own topology** carries for it. 10 kcal/mol is
34 times the energy a stretching mode has at 300 K, so it is not a geometry that
thermal motion explains and it is not something the minimisation should be asked
to absorb: it is the mark of two pieces stitched together. The usual causes are
a loop or a domain **grafted** from another structure, a chain gap that was
closed by hand, or a residue a template rebuilt onto coordinates that were not
its own.

**What to do:** look at the residues the message names in the structure you
started from — the bond is almost always exactly at the junction. Rebuild that
junction (`--on-gaps model`, §7.4, or the tool that built the model) instead of
letting the minimisation pull on it. If you are sure the geometry is the one you
want, `--allow-strained` carries on.

**A warning, not an abort, in three cases.** A strained bond to a
**hydrogen**: SHAKE resets it and the minimisation runs before the dynamics. A
bond **between two residues that is not the peptide bond** (a disulfide, a
metal–ligand bond, a declared adduct): its length came in with the structure
under a limit you set, not from the preparation. And a peptide bond more than
**5 σ** from its crystallographic value but under 10 kcal/mol (around 1.42 Å):
that is the line the wwPDB validation report uses to flag a bond for
inspection, and deposited structures do contain such bonds. All three are worth
a look at the junction all the same.

### pdb2pqr aborts with "Too few atoms present to reconstruct or cap residue"

**What is happening:** an amino acid appears in the structure but with an
incomplete backbone (1UNL brings GLY D294 with only the N). It is not a gap:
the residue is there, mutilated, and pdb2pqr has nothing to rebuild it with.

**What molechestra does:** if the residue is the **tip** of a chain (missing N, CA
or C), `separate` removes it on its own and says so in the log (`QUITADO GLY
D294...`) and in `state.json` (`removed_terminal_residues`): at the tip no gap
is left. If it is **in the middle**, it does not touch it (removing it opens a
gap) and `protonate` aborts saying which one it is.

**What to do** in that case: delete that residue from the input structure and
run again deciding the 1-residue gap with `--on-gaps model` or `--on-gaps ter`,
or complete it with an external modeller.

### "REMOVED the OXT of ...": a terminal O that is not bonded to its C

**What is happening:** some depositions carry an OXT that is far from the C of
its own residue, so it cannot be the second O of the carboxylate. In 1HZY the
OXT of SER A365 is 3.27 A from its C and 1.32 A from the CB (the deposit itself
lists that C-OXT as a bond outlier). Kept, `validate` would abort on the
overlap.

**What molechestra does:** `separate` removes any OXT that is farther from its C
than 2.5 A (the same cutoff `validate` uses to say that a bond cannot be a
real chemical bond), names it in the log and in `state.json`
(`removed_detached_oxt`, with the distance), and `protonate` (pdb2pqr) puts the
OXT back from the template, bonded to the C. A normal OXT is never touched.

**What to do:** nothing, unless the C terminus matters for your question: the
rebuilt OXT comes from the template, not from the density (in 1HZY that whole
residue has B at the cap, 100, in both chains), and the minimisation settles it.

### The chain starts with a proline: molechestra works around it on its own

**What is happening:** pdb2pqr 3.6.1 picks the N-terminus by counting the heavy
neighbours of the first residue's N. In a proline the ring N always has two (CA
and CD), but if the **CD is not in the crystal** only one is counted, it gives
it the 3-H terminus and then blows up while placing them (`AttributeError:
'NoneType' object has no attribute 'coords'` in `rebuild_tetrahedral`). That is
the case of 1UOU, which opens at PRO A33 with the CG and the CD absent (`REMARK
470`). It is a pdb2pqr defect and does not depend on the pKa: with
`--titration none` it fails just the same.

**What molechestra does:** if some chain starts with a PRO **without the CD**, it
runs pdb2pqr through a wrapper (`pdb2pqr_worker.py`) that gives that proline
the 2-H terminus, which is the one pdb2pqr itself uses when the PRO is
complete. The result is the **NPRO** unit: two H on the ring N and charge
**+1** (the cation; proline's nitrogen is secondary, which is why it carries
two H and not three). It is the same unit tleap builds with ff14SB for a first
PRO residue, so the state of the terminus in the MD does not change. It is
stated in the log and noted in `state.json` (`nterm_pro_patch`). If the PRO is
complete nothing is needed and molechestra calls `pdb2pqr30` as usual.

At pH 7.4 that terminus ends up **protonated**, which is the majority species:
PROPKA estimates pKa 7.81 for it, i.e. ~72 % cation. It is an estimate, not a
measurement: PROPKA's model value (8.00) was measured on alanine pentapeptides
and there is no proline-specific one. In any case there is no alternative in
the force field: ff14SB only brings `NPRO`, charged.

**If it still aborts:** the message names the proline. Both ways out change the
end of the chain, so they are chosen deliberately: complete that PRO (the CG
and the CD), or the residues missing before it (see SEQRES), with an external
modeller; or remove the PRO from the input so that the chain starts at the next
residue. If the PRO had an ACE cap the same thing happens, because molechestra
strips the caps from the pdb2pqr input.

### pdb2pqr blows up with another Python traceback while applying the pKa

**What is happening:** pdb2pqr fails internally (an exception such as
`AttributeError`, not a message about the structure) while computing or
applying PROPKA's pKa.

**What to do:** `protonate` says so when aborting. First, repeat with
`--pdb2pqr-extra "--log-level DEBUG"` to see which residue it stops at and fix
the input. If that is not possible, `--titration none` (no PROPKA: standard
states and the His at `--his-default`) and fix the titratable residues of the
site that matter with `--res-state`. That changes the protonation with respect
to the default: decide it deliberately.

### The net charge does not come out as zero

`validate` aborts. It is almost always the formal charge of the ligand or of
the cofactor. Check that the SMILES has the right protonation and look at what
charge molechestra deduced for the cofactor in the `param` log.

### tleap aborts because of "PLACEHOLDER"

`cofactors/nadph.prep` and `nadph.frcmod` are documented placeholders, not real
parameters, and molechestra aborts rather than producing a system with no physical
sense. Ryde's published parameters come with molechestra (§9):

```bash
--cofactor nadph-ryde        # NADPH (−4);  nadp-ryde / nadh-ryde / nad-ryde
```

Or pass no `--cofactor-prep`/`--cofactor-lib` at all and let molechestra
parameterise it on its own (RESP, §7.4.2), which is what it does by default.

### The chosen pose does not look reasonable

Look at `pose_table.json`: it brings every pose with its affinity and its
reactive distance. If the automatic criterion picked something odd, use the
flow of [section 6.3](#63-stopping-at-the-docking-and-choosing-the-pose-by-hand).

A useful check: the `placepose` log prints a **control distance** measured on
the ligand once placed. It has to match the distance the pose was chosen by; if
it does not match, the program warns you.

### The docking centred the box in the wrong place

In apo mode, fpocket can rank first a cavity that is not the catalytic site.
Use `molechestra pockets` to see them, `--review-pocket` to choose, or give it the
coordinates directly with `--center-on xyz --center-xyz X,Y,Z`.

### `pmemd.cuda` is not there

It does not come with free AmberTools. To test, `--engine sander`. For
production you need licensed Amber with a CUDA build; `molechestra doctor` says
where to download it from.

### The MD takes up too much disk

`--ntwprt auto` saves only the solute (8-10 times less). And `--ntwx` sets how
often it is saved: with 1000 (default), one frame every 2 ps, which is more
than enough for RMSD, RMSF, distances and clustering.

---

## 12. Files it produces

In the working folder, on top of each stage's intermediates:

| File | What it is |
|------|------------|
| `<SYS>.prmtop` / `<SYS>.inpcrd` | Solvated topology and coordinates |
| `complex.pdb` | The assembled complex, before solvating |
| `LIG_pose.pdb` | The ligand in the chosen pose |
| `pose_table.json` | Every pose with affinity and reactive distance |
| `validation.json` | Net charge, number of atoms, counts, salt, bonds and geometry |
| `center.json` | Centre and size of the docking box |
| `state.json` | Which stage ran, with which arguments and what it produced |
| `mini1/2/3.in`, `heat.in`, `eq1..eqN.in`, `md.in` | Amber inputs |
| `<SYS>.prmtop.pre-hmr` | Topology without repartitioning, if you used `--hmr` |
| `run_replicas.sh` | Replica orchestrator |
| `dock_energies.json` | Methods record of the docking: engine and version, box, sampling settings, seeds and **convergence verdict** |
| `dock_out_pocket<N>_run<M>.pdbqt` | Poses from each independent run (the backing of the convergence analysis) |
| `logs/` | One log per run, with the full output of each tool |
| `rep1/`, `rep2/`, `rep3/` | Trajectories, one folder per replica |
| `analysis/` | What `molechestra analyze` leaves (§8): `SUMMARY.md`, `summary.json`, `data/`, `cpptraj/`, clusters in PDB |
| `site_check.json` + `site_check/` | Verdict of the equilibration site check (§8) and the cpptraj inputs and logs it was measured with |
| `site_gate.conf.json`, `rep*/site_gate.json` | With `--unrestrained-ligand`: what the site gate of `run_replicas.sh` follows, and its verdict for each replica (allowed / stopped / skipped) before its production (§8, "The site gate") |

`state.json` is what makes resuming possible: it stores the hash of the outputs
and the arguments of each stage, and that is how `--skip-existing` knows what
is still valid and what has to be redone.

`dock_energies.json` is the one to look at (or cite) for the methods section:
it carries everything the literature asks you to report about a docking.

**Working directories from older versions.** Until November 2026 the files
molechestra produces had Spanish names (`RESUMEN.md`, `informe.html`,
`METODOS.<lang>.md`, `ARMADO.json`, `entrada.cif`, `enlaces.json`,
`correr_modos.sh`, `coordenadas_finales/`...). Everything is now written with
the English names in this manual, but a working directory made before still
works: wherever molechestra reads back an earlier output (resuming, `--skip-existing`,
`analyze`, `bundle`, `methods`) it takes the old name when the new one is not
there. The old files are never renamed or deleted.

---

*This manual goes with the code. The repository's `README.md` covers the
implementation details and the design decisions.*
