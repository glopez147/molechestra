# molechestra

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25780725.svg)](https://doi.org/10.5281/zenodo.25780725)

A **general-purpose CLI pipeline** for the preparation and molecular dynamics
(MD) of **protein–cofactor–ligand** complexes. Given any protein, any cofactor
and any ligand (as SMILES), it reproducibly produces solvated
`prmtop`/`inpcrd` files, the MD inputs and a replica orchestrator.

It is a small CLI that **orchestrates external tools** (gemmi, pdb2pqr, RDKit,
AutoDock Vina, Meeko, OpenBabel, fpocket, AmberTools 26) through `subprocess`,
with Python logic only where it is really needed (ligand embedding with RDKit,
Kabsch superposition). No server, no database (there is an optional window,
`molechestra gui`, that only builds the command line): **the state between stages is
files on disk**, so any stage can be re-run or inspected on its own.

> **[`PROJECT.md`](PROJECT.md)** is the master document: architecture, file
> contracts, closed decisions, verification status, known risks and roadmap.
> This README is the usage manual; the long-form one is
> [`MANUAL.md`](MANUAL.md).
> For membrane systems, [`docs/comparison_proprep.md`](docs/comparison_proprep.md)
> compares molechestra with ProPrep point by point, with sources.
>
> The scientific defaults come from a validated protocol (the originating
> project was *Saccharomyces* IRED enzymes + NADPH + a dihydro-β-carboline
> iminium) and are not changed without an explicit reason; every one of them is
> documented with its source.

**Target environment:** native Ubuntu (or WSL2/Ubuntu) with Miniconda and **a
single conda env** holding the whole stack.

**License:** GPL-3.0-or-later (see [`LICENSE`](LICENSE)). If you use molechestra in
published work, cite it as described in [`CITATION.cff`](CITATION.cff).

**History and provenance:** molechestra was developed under the working name mdprep. This
repository starts from a single commit exported from the private development repository, and every
later commit is exported from it too (each names its source commit in its message). Commit hashes cited in [`ANALISIS.md`](ANALISIS.md) and
[`PROJECT.md`](PROJECT.md) refer to that private history, which is archived and available from the
author on request; those commits do not exist here.

---

## 1. Installation (one command)

```bash
python -m molechestra install      # or, if you already have the command:  molechestra install
```

`install` does everything that does **not** require registration:

1. finds `mamba`/`conda` (if there is neither, it prints how to install
   Miniforge);
2. creates (or completes) the single conda env **`molechestra`** with the whole
   stack: gemmi, pdb2pqr+PROPKA, RDKit, Meeko, AutoDock Vina, Open Babel,
   **fpocket**, AmberTools 26 (`dacase` channel), NumPy;
3. installs `molechestra` itself inside that env;
4. prints, in a separate block, **what you have to download by hand** (because
   of a licence or an institutional registration), **why**, **from where** and
   **where to put it** so that `molechestra` finds it.

Options: `--dry-run` (only show the commands), `--yes` (do not ask),
`--env-name NAME`, `--conda mamba|conda|micromamba`, `--check` (= `doctor`).

```bash
conda activate molechestra
source $CONDA_PREFIX/amber.sh   # essential gotcha: this is what sets AMBERHOME
molechestra doctor                   # what is there, what is missing, how to get it
```

`molechestra doctor` exits with **code 2** if something mandatory is missing, so it
is usable in scripts. The equivalent manual installation is
`conda env create -f environment.yml` (both `environment.yml` and the installer
are generated from the same inventory, `molechestra/toolchain.py`).

### What you have to download by hand (and where to put it)

None of it is needed to **prepare** systems: the `s01..s11` pipeline runs end to
end with the automatic stack alone.

| Program | What for | Why manual | Where to install it |
|---------|----------|------------|---------------------|
| **Amber (`pmemd.cuda`)** | production MD on GPU | paid academic licence: form at [ambermd.org](https://ambermd.org/GetAmber.php) | wherever you like (e.g. `$HOME/amber24`) plus `source $HOME/amber24/amber.sh` in `~/.bashrc`. In the meantime: `molechestra run --engine sander` (CPU, already installed) |

RESP HF/6-31G(d) charges (the default) need **nothing** manual: they are
computed by Psi4 (LGPL, conda-forge), which `molechestra install` puts in the
separate env `molechestra-qm`. Gaussian is not required.

> **You do not have to download cofactor parameters.** The published sets (Ryde
> for NAD/NADH/NADP/NADPH, Walker, Sühnel, Stuchebrukhov) ship inside the
> package under `molechestra/cofactors/published/` and are used with
> `--cofactor nadph-ryde`. See **§6.4**. And if you pass none at all, `param`
> computes them itself (RESP HF/6-31G(d), §6.0).

Every subcommand runs a **preflight** that checks that the env is active, that
the binaries it needs are on the PATH and that `AMBERHOME` is set; if something
is missing it aborts with instructions **before touching anything** (and points
you at `molechestra install` / `molechestra doctor`).

> If you drive molechestra **from Windows/PowerShell into WSL**, always pass commands
> as a `.sh` file, never as a complex inline string. `molechestra` already does this
> internally (it writes its scripts to `<work>/scripts/`).

---

## 2. The pipeline: 11 stages = 11 subcommands + `all`

| # | Subcommand | What it does | Tool |
|---|-----------|--------------|------|
| 1 | `separate`  | CIF→PDB; splits protein/cofactor; locates the docking box centre (cofactor or pocket) | gemmi + fpocket |
| 2 | `protonate` | pH plus AMBER renaming (HID/HIE/HIP/ASH/GLH/LYN/CYX/CYM) plus disulfides | pdb2pqr/PROPKA |
| 3 | `ligprep`   | SMILES→3D (ETKDGv3 seed 42 + MMFF) → pdbqt | RDKit + Meeko |
| 4 | `recprep`   | protein(H) + cofactor(H) → rigid receptor | OpenBabel |
| 5 | `dock`      | docking with the `publication` preset (20 Å box that grows if the ligand does not fit, exhaustiveness 32, 20 poses, **3 independent runs** with a convergence measurement); with several candidate pockets it docks in all of them and keeps the best | AutoDock Vina |
| 6 | `param`     | GAFF2 plus RESP HF/6-31G(d) charges (ABCG2 with `--am1bcc`) → `.lib` + `.frcmod`, for ligand and cofactor | antechamber + Psi4/resp + parmchk2 |
| 7 | `placepose` | pose selection (productive distance / affinity) plus Kabsch | RDKit + NumPy |
| 8 | `assemble`  | protein + cofactor (atom map) + ligand → `complex.pdb` | (Python) |
| 9 | `tleap`     | ff14SB+TIP3P+gaff2; two passes: neutralise+solvate, then 150 mM salt (configurable, with whichever ion you want); optional `--hmr` | tleap |
| 10| `validate`  | net charge 0, counts, NATOM prmtop==inpcrd, salt concentration, impossible bonds, D-amino acids and overlapping atoms | parmed + cpptraj |
| 11| `md-inputs` | writes the mini/heat/eq/md `.in` files plus the orchestrator | (Python) |
| — | `run`       | runs the MD on systems that are already prepared | pmemd.cuda / sander |

`all` chains stages 1–11 (preparation) and **stops at the first failure**.

There are also utilities outside the chain:

| Subcommand | What it does |
|------------|--------------|
| **`gui`**  | **a basic window** (Linux) with every option and its default; it builds the command and runs it in the terminal exactly as if you had typed it. The CLI does not change. Options that would be ignored are greyed out (an `analyze` option whose analysis is not going to run, a clustering parameter of another algorithm), and the program's own validators run **before** launching, so an abort shows up now and not hours later |
| `install`  | installs everything automatic and lists what must be downloaded by hand |
| `doctor`   | toolchain diagnosis (exit 2 if something mandatory is missing) |
| `pockets`  | runs fpocket and shows the pockets with their centre and suggested box |
| `params`   | parameter library: list / register cofactors / delete |
| `batch`    | prepares (and optionally runs) several substrates from a `.smi`; with `--proteins-file`/`--proteins-dir`, N proteins × M substrates |
| **`modes`** | **how many distinct binding modes** the docking left. See §7.7 |
| **`redock`** | **validates the docking** against a known pose. See §7.7 |
| **`crossdock`** | **validates the docking** with the ligands of OTHER structures of the same protein |
| **`mcpb`** | **full MCPB.py with Psi4** (no Gaussian) on a hand-written input. See §4.4 |
| **`env`** | **environment fingerprint**: versions, paths, code digest, conda export, Apptainer. See §7.6 |
| **`methods`** | **the methods section**, written from `state.json`. See §7.6 |
| **`bundle`** | **the Zenodo deposit** with checksums and metadata. See §7.6 |
| **`export`** | **takes the prepared system to OpenMM or GROMACS** (same protocol, different engine). See §7.5 |
| **`analyze`** | **analyses trajectories that have already been run** (receptor/ligand/complex RMSD, RMSF, PCA, ligand clustering, reactive distance, hydrogen bonds, contacts). See §7 |

> **HETATM records that are not the cofactor.** `separate` lists everything it
> discards (waters, cryoprotectants, co-crystallised ligands) and **aborts** if
> it finds metal ions or prosthetic groups (ZN, MG, MN, FE, CU, NI, CO, CA, SF4,
> FES, F3S, HEM…, and **any residue containing a metal atom**, whatever it is
> called): dropping them would give an incorrect system that `validate` cannot
> detect. Ways out: `--keep-ions` for monoatomic ions (non-bonded model, §4.4),
> or `--metal-sites mcpb` for the bonded model with MCPB.py + Psi4 (§4.4); for a
> cluster or prosthetic group, `--cofactor-resname <that group>` **with
> published or MCPB.py parameters** (`--cofactor-lib`/`--cofactor-prep` +
> `--cofactor-frcmod`): `param` does not parameterise a metal-containing
> cofactor on its own and aborts if asked to; or `--ignore-het` to carry on
> without it, knowingly.

### Chaining everything

```bash
molechestra all \
  --structure systems/P53110.cif \
  --smiles "C1=[NH+]CCc2c1[nH]c1ccccc21" \
  --cofactor-resname NDP --cofactor nadph-ryde \
  --center-atom C4N --cof-reactive C4N \
  --lig-reactive 1 --select-by distance \
  --ph 7.4 --salt-mM 150 \
  --system-name P53110 -o systems/P53110
```

Each stage leaves inspectable intermediates in the work dir (`-o`) and prints a
summary (counts, control distances, warnings).

> For the **cofactor-free** case (fpocket finds the pocket), there is a complete
> end-to-end example in **§4.5**.

---

## 3. Logs and live output

- Every run writes a log to `<work>/logs/molechestra_<subcommand>_<date>.log` (full
  DEBUG level) **as well as** to the console (`--verbose` / `--quiet`).
- The log records the **exact external command**, its stdout/stderr, and the
  **pipeline decisions**: His/Asp/Glu/Lys/Cys reassignments, disulfides, chosen
  pose (affinity plus productive distance), number of waters and NaCl pairs,
  tleap warnings, control distances. That is enough to audit or reproduce a run.
- The output of each subprocess is **streamed line by line** to the console
  while it is written to the log (a *tee*): in the foreground you watch docking,
  tleap and MD advance in real time.

---

## 4. Choosing the centre of the docking box

`--center-on {cofactor,pocket,residues,ligand,xyz}`:

- **`cofactor`** (default *when there is a cofactor*): centre = `--center-atom`
  of the cofactor (default `C4N` of NADPH). Without `--center-atom`, if the
  cofactor has no C4N, molechestra uses the reactive atom of its species (N5 of a
  flavin, FE of a heme) or, if that is unknown, its centroid.
- **`residues`**: centroid of a given set of residues (§4.3).
- **`pocket`** (default *in apo mode*): **fpocket** finds the pockets and
  docking goes into the most likely one — see §4.1.
- **`ligand`**: centre = centroid (or `--center-atom`) of a previous ligand
  position present in the structure (co-crystallised / reference pose).
  Requires `--ligand-ref-resname RES`. If no ligand is available, you get a
  clear error.
- **`xyz`**: explicit centre with `--center-xyz X,Y,Z` (plus `--box`).

`--box` is `20,20,20` Å by default; if nobody set it (neither `--box` nor
fpocket) and the ligand does not fit with a 4 Å margin, the box grows on its own
and says so. A box you asked for is never touched. `--exhaustiveness 32`,
`--poses 20`, `--seed 42`.

```bash
molechestra dock --center-on ligand --ligand-ref-resname LIG -o work
molechestra dock --center-on xyz --center-xyz -12.237,-11.724,-3.049 -o work
```

### 4.1 Proteins WITHOUT a cofactor: fpocket finds the pocket

When the protein has no cofactor to anchor the active site to, there is no
centre atom. You run in **apo mode** (`--no-cofactor`, or simply without
`--cofactor-resname`) and the centre comes from **fpocket**, which ranks the
pockets by its *Score*. Three routes, all of them explicit:

```bash
# a) the MOST LIKELY pocket (default)
molechestra all --no-cofactor --structure prot.pdb --smiles "..." \
           --center-on pocket --pockets 1 -o systems/APO

# b) the TWO most likely: it docks in both and the best affinity wins
molechestra all --no-cofactor ... --center-on pocket --pockets 2

# c) choose by hand from the table (interactive)
molechestra all --no-cofactor ... --center-on pocket --review-pocket

# d) I already know the pocket: give the centre and box size (no fpocket)
molechestra all --no-cofactor ... --center-on xyz \
           --center-xyz 12.4,-3.1,8.7 --box 22,22,22
```

To look at the pockets **before** deciding (for instance to copy the
coordinates into AutoDock/AutoDockTools, or into option **d**):

```bash
molechestra pockets --protein protein_raw.pdb -o work
#   rank | score  | drug  | volume(A^3) | n_alpha | centre (x, y, z)  | box (A)
#      1 |  0.412 | 0.011 |      1004.5 |      61 |  12.437, -3.109, 8.702 | 22,22,22
#      2 |  0.198 | 0.003 |       512.0 |      35 |  -4.220, 11.884, 1.045 | 20,20,20
```

Details:

- The centre is the **barycentre of the pocket's alpha spheres** and the box is
  sized to its extent plus `--pocket-pad` (4 Å per side by default), clamped to
  \[20, 30] Å. An explicit `--box` **always wins**.
- `--pocket-min-score S` discards pockets below a threshold.
- With several candidates, `dock` keeps the poses of each one
  (`dock_out_pocket<rank>.pdbqt`) and the comparison in `dock_candidates.json`;
  the winner becomes `dock_out.pdbqt` for the rest of the pipeline.
- In apo mode, `placepose` uses **`--select-by affinity`** by default (without a
  cofactor there is no "productive geometry"); asking for `--select-by distance`
  without a cofactor is an explicit error.
- `recprep`, `assemble` and `tleap` skip the cofactor block automatically.
- The raw fpocket results stay in `<work>/fpocket/` and the summary in
  `<work>/pockets.json`.

---

### 4.2 Chain gaps and SMILES checks

```bash
molechestra all ... --on-gaps model --max-gap 8   # rebuilds short internal loops
```

`--on-gaps model` uses **PDBFixer** to rebuild **internal** gaps of up to
`--max-gap` residues (default 10); terminal and long gaps are left alone, and if
an internal gap is longer than `--max-gap`, `separate` stops and lists the
options. This happens in `separate`, before protein and cofactor are split, and
the original structure is kept as `full.pdb.pre-loops`. Each loop is refined
with OpenMM and discarded if it brings D-amino acids, cis peptide bonds or
clashes (details in MANUAL §7.4).

On top of that, `ligprep` looks at the SMILES and warns (it never changes it) if
it has groups that are usually ionised at physiological pH, and if there are
unspecified stereocentres — in which case it says which one ETKDG picked. A
specified stereocentre that the 3D structure does not respect is a hard error.
To silence the first: `--no-check-protonation`.

### 4.3 When you already know the catalytic residues

The fpocket ranking may miss the active site. If you know the residues:

```bash
molechestra all ... --center-on residues --center-residues 'A:187,A:241'
```

Centre = centroid of the heavy atoms of those residues; the box follows the same
rule as fpocket. It accepts ranges and chains (`'A:187,A:120-122,B:45'`) and
**aborts** if any of them is not in the structure.

### 4.4 Keeping crystallographic waters and metals

```bash
molechestra all ... --keep-waters site --water-radius 6   # bridging waters of the site
molechestra all ... --keep-ions                           # Zn, Mg, Fe... Li/Merz 12-6
```

`--keep-waters {none,site,all}` keeps the crystallographic waters (the oxygen
only; tleap rebuilds the hydrogens). If the docked ligand ends up on top of one
of them (O closer than 2.2 Å to a heavy atom), `assemble` removes it: the ligand
displaced it. `--keep-ions` keeps the **monoatomic** ions with the Li/Merz
non-bonded model (`--ion-model`, default `126`; `1264` = 12-6-4 with its C4
term).

**Bonded metal sites (`--metal-sites auto`, the default).** If the site matches
one of the packages in `cofactors/published/metal/` that are taken from outside
and ask for no redox or spin state, it is built **bonded** without asking for
anything: **[Fe4S4(SCys)4]²⁻** clusters (Carvalho & Swart)
and **tetracoordinate Zn** (ZAFF: Cys₄, Cys₃His, Cys₂His₂, CysHis₃, Asp₂His₂,
AspHis₃, His₄, His₃+water). The coordinating residues are renamed to the
package's unit and the metal–ligand bond is declared to tleap. Zn with 3 His
plus water (carbonic anhydrase) requires `--zn-water h2o|oh`. With
`--keep-ions`, Zn goes through the non-bonded model even if ZAFF covers it. Both
packages ship corrected with respect to what was distributed (see their README):
the Fe4S4 one carried the C/O carbonyl charges of the cross-linked Cys, and ZAFF
overwrote the LJ parameters of every carboxylate in the protein. The other
packages in that folder need a flag that says what the crystal does not show,
and the run stops and asks for it: the pentacoordinate P450 haem b with an
axial Cys (`--heme-state fe3-hs`; also taken from outside, it is the model of
the official MCPB.py tutorial and has no parameters paper of its own) and the
[Fe2S2] and [Fe3S4] clusters (`--fes-state`), which were **derived here** with
MCPB.py + Psi4. Anything that matches no package still aborts, unless you ask
for MCPB.py.

Verified against carbonic anhydrase II (3KS3): the catalytic Zn²⁺ goes in,
`tleap` reports `Errors = 0` and the total charge is exactly +2.000000.

**Without a package: `--metal-sites mcpb`.** **Monoatomic** metals
that no package covers (penta/hexacoordinate Zn, or Zn with a bidentate Glu, Cu,
Fe, Mn, Co, Ni) are built bonded with **MCPB.py**, which runs the QM with
**Psi4** (the `molechestra-qm` env) instead of Gaussian: B3LYP/6-31G\*, optimisation
of the small model, a Hessian restricted to the rows of the metal and its
ligands, and a Merz–Kollman ESP of the large model. That is hours of QM, and the
result is stored in the library (`metal_mcpb/`).

```bash
molechestra all ... --metal-sites mcpb                                   # 5CPA
molechestra all ... --metal-sites mcpb --mcpb-metals ZN --keep-ions      # 8TLN: Zn bonded, Ca not
molechestra all ... --metal-sites mcpb --metal-charge CU=2 --metal-spin CU=2
molechestra mcpb --mcpb-input site.in     # hemes, clusters: a hand-written MCPB input
```

Validated against the official MCPB tutorial (1OKL): with the same ESP the RESP
charges agree with Gaussian's (RMS 0.0014 e); the force constants differ between
−4 % and +9 % (PROJECT.md §5.25).

---

## 4.5 A complete example: a protein WITHOUT a cofactor, end to end

The case: an **apo** hydrolase (one chain, no cofactor, unknown active site) and
a ligand given as SMILES. The whole run is shown: environment → pockets →
preparation → validation → MD. *The numbers in the console output are
illustrative; the lines are the ones each stage really prints.*

### Step 0 — environment ready

```bash
conda activate molechestra
source $CONDA_PREFIX/amber.sh
molechestra doctor          # exit 0 = the preparation pipeline can run
```

### Step 1 — look at the pockets before deciding (recommended)

```bash
molechestra pockets --protein systems/APO1/hydrolase.pdb -o systems/APO1
```

```
pockets: pockets detected by fpocket (sorted by score):
  rank | score  | drug  | volume(A^3) | n_alpha | centre (x, y, z)           | box (A)
  -----+--------+-------+-------------+---------+----------------------------+-----------------
     1 |  0.412 | 0.011 |    1004.500 |      61 |   12.437,  -3.109,   8.702 | 22,22,22
     2 |  0.198 | 0.003 |     512.000 |      35 |   -4.220,  11.884,   1.045 | 20,20,20
     3 |  0.121 | 0.001 |     301.200 |      19 |   22.010,   4.550, -12.330 | 20,20,20

To dock into the best pocket:
  molechestra all --center-on pocket --pockets 1 ...
To fix it by hand (the exact equivalent of #1):
  molechestra all --center-on xyz --center-xyz 12.437,-3.109,8.702 --box 22,22,22 ...
```

Contrast this with what you know about the enzyme (catalytic residues,
homologues with a ligand bound). If pocket #1 is not the site you expect, you
have `--pockets 2`, `--review-pocket` or simply `--center-on xyz`.

### Step 2 — full preparation (a single line)

```bash
molechestra all \
  --structure systems/APO1/hydrolase.pdb \
  --smiles "CC(=O)Oc1ccccc1C(=O)[O-]" \
  --no-cofactor \
  --center-on pocket --pockets 1 \
  --resname LIG --select-by affinity \
  --ph 7.4 --salt-mM 150 \
  --system-name APO1 -o systems/APO1
```

| Flag | Why in this case |
|------|------------------|
| `--no-cofactor` | there is no cofactor to split off or parameterise (it can be omitted: without `--cofactor-resname`, apo mode switches on by itself, but being explicit documents the intent) |
| `--center-on pocket --pockets 1` | the active site comes from fpocket, most likely pocket |
| `--select-by affinity` | **the default in apo mode**: without a cofactor there is no "productive geometry" to measure |
| `--resname LIG` | the ligand's name in the `.lib` and in the complex |
| `--ph 7.4 --salt-mM 150` | protocol defaults (listed here to leave a record) |

Console output (abridged, one stage per block):

```
======== stage: separate ========
separate: protein = 2278 atoms, 1 chains
separate: APO MODE (no cofactor). The active site will be located with fpocket or with the box you pass by hand.
pockets: pockets detected by fpocket (sorted by score):
  rank | score  | drug  | volume(A^3) | n_alpha | centre (x, y, z)           | box (A)
     1 |  0.412 | 0.011 |    1004.500 |      61 |   12.437,  -3.109,   8.702 | 22,22,22 <=
     2 |  0.198 | 0.003 |     512.000 |      35 |   -4.220,  11.884,   1.045 | 20,20,20
separate: using pocket #1 (highest score). To try #2 as well:  --pockets 2   |  to choose by hand:  --review-pocket   |  to set it yourself:  --center-on xyz --center-xyz X,Y,Z
separate: candidate box #1 centre=[12.437, -3.109, 8.702] box=[22.0, 22.0, 22.0]  (fpocket: pocket #1 (score=0.412, drug=0.011, vol=1004.500 A^3))

======== stage: protonate ========
protonate: A 45    HIS -> HIE
protonate: A 112   ASP -> ASH
protonate: 9 state reassignments, 2 disulfides
protonate: protein_amber_H.pdb (with H, 4577 atoms), protein_amber.pdb (heavy, 2278 atoms)

======== stage: ligprep ========
ligprep: SMILES ok | formal charge = -1 | atoms (with H) = 20 | seed = 42

======== stage: recprep ========
recprep: receptor WITHOUT cofactor (apo mode): the protein only. The active site is defined by the docking box (fpocket or --center-xyz).
recprep: rigid receptor -> receptor.pdbqt

======== stage: dock ========
dock: box #1 | centre=[12.437, -3.109, 8.702] | box=[22.0, 22.0, 22.0] | exhaustiveness=32 | poses=20 | seed=42 | sf=vina  (fpocket: pocket #1 ...)
dock: box #1 -> 20 poses | best affinity = -8.10 kcal/mol
dock: 20 poses. Best affinity = -8.10 kcal/mol; worst = -5.90

======== stage: param ========
param: resname=LIG charge(-nc)=-1 forcefield=gaff2 charges=resp ref=lig_ref.pdb
  [antechamber] ... (GAFF2 types + ABCG2 charges as a fallback)
resp: LIG: SCF done, 16379 grid points, 20 s in total
param: ligand LIG -> LIG.mol2, LIG.frcmod, LIG.lib (resp charges)
params: ligand stored in the library -> .../cofactors/ligands/LIG-BSYNRYMUTXBXSQ-UHFFFAOYSA-M-qm1-gaff2-resp

======== stage: placepose ========
placepose: apo mode -> criterion = Vina affinity (there is no cofactor to measure a productive geometry against).
placepose: chosen pose = #1 | affinity=-8.10 kcal/mol | reactive_dist=n/a (criterion: affinity)
placepose: Kabsch superposition RMSD=0.021 A (13 heavy atoms matched)
placepose: LIG_pose.pdb written (20 atoms, names from the .lib)

======== stage: assemble ========
assemble: no cofactor (apo mode): complex = protein + ligand.
assemble: protein 2278 heavy atoms
assemble: ligand 1 copy/copies, 20 atoms each

======== stage: tleap ========
tleap: system WITHOUT cofactor (apo mode): no cofactor parameters are loaded.
tleap: pass 1 (neutralise + solvate oct buffer 10.0 A, count waters)
tleap: waters counted = 11842 -> N NaCl pairs = 32 (salt=150.0 mM)
tleap: pass 2 (neutralise + solvate + 32 NaCl pairs + saveamberparm)
tleap: APO1.prmtop + APO1.inpcrd generated

======== stage: validate ========
validate: net charge = 0.0000
validate: NATOM prmtop=39996 inpcrd=39996
validate: LIG=1 (expected 1) | no cofactor (apo mode)
validate: WAT=11778 Na+=33 Cl-=32 | salt=150.79 mM (requested 150.0)
validate: OK - consistent system (charge 0, NATOM matches, counts correct).

======== stage: md-inputs ========
md-inputs: wrote mini1/2/3.in, heat.in, eq1/eq2/eq3/eq4/eq5, md.in (prod=50 ns, nstlim=25000000, md.in ntpr=1000 ntwr=1000 ntwx=1000 ntwe=1000) + run_replicas.sh
md-inputs: equilibration in 5 stages of 100 ps, restraints 5.0 -> 2.0 -> 1.0 -> 0.5 -> 0.0 kcal/mol (500 ps in total)
md-inputs: thermostat=langevin (gamma_ln=2.0 ps^-1), barostat=mc, T=300.0 K, dt=0.002 ps
md-inputs: 3 replicas x 50 ns = 150 ns of sampling; 25000 frames per replica (one every 2 ps)
all: completed (separate .. md-inputs).
```

### Step 3 — what is left in the work dir

```
systems/APO1/
  hydrolase.pdb  full.pdb  protein_raw.pdb        # input + normalised + protein
  fpocket/  pockets.json  center.json             # pockets: raw, summary, chosen box
  protein.pqr  protein_amber_H.pdb  protein_amber.pdb
  lig.sdf  lig.pdbqt  lig_ref.pdb                 # ligand from SMILES
  recN.pdb  receptor.pdbqt                        # rigid receptor (protein only)
  dock_out.pdbqt  dock_energies.json  dock_candidates.json
  LIG.mol2  LIG.frcmod  LIG.lib                   # GAFF2/RESP parameters
  LIG_pose.pdb  pose_table.json  complex.pdb
  solv_p1.pdb  solv.pdb  leap.log
  APO1.prmtop  APO1.inpcrd  validation.json       # <- the finished system
  mini1.in mini2.in mini3.in heat.in eq1..eq5.in md.in  run_replicas.sh
  scripts/  logs/  state.json
```

The files worth reading before spending GPU time:

| File | What it tells you |
|------|-------------------|
| `pockets.json` | every pocket with its score, volume, centre and box |
| `center.json` | which box was finally used and where it came from (`source`) |
| `dock_candidates.json` | the affinity of each pocket tried and which one won |
| `pose_table.json` | the 20 poses with their affinity, and the chosen one |
| `validation.json` | net charge, NATOM, counts, salt, bonds and geometry (the hard checks) |

> The measured salt ends up ~0.8 mM above the requested value because salt
> **replaces** waters with ions after solvation; the protocol's acceptance range
> (149.9–151.6 mM) already allows for it.

### Step 4 — run the MD

```bash
# a test on CPU (sander ships with AmberTools)
molechestra run -o systems/APO1 --systems systems/APO1 --engine sander

# production on GPU (needs a licensed Amber; see §1)
molechestra run -o systems/APO1 --systems systems/APO1 --engine pmemd.cuda
```

To change the production run before launching:

```bash
molechestra md-inputs -o systems/APO1 --prod-ns 100 --replicas 5 --engine pmemd.cuda
```

### Step 5 — variants of the same case

```bash
# (a) try the TWO most likely pockets and keep the best
molechestra all --structure systems/APO1/hydrolase.pdb --smiles "CC(=O)Oc1ccccc1C(=O)[O-]" \
           --no-cofactor --center-on pocket --pockets 2 \
           --system-name APO1b -o systems/APO1b
```

```
dock: 2 candidate boxes -> docking in all of them and comparing
dock: box #1 -> 20 poses | best affinity = -8.10 kcal/mol
dock: box #2 -> 20 poses | best affinity = -6.30 kcal/mol
dock: pocket comparison:
  box #1  best affinity -8.10 kcal/mol  centre=[12.44, -3.11, 8.7] <= chosen
  box #2  best affinity -6.30 kcal/mol  centre=[-4.22, 11.88, 1.05]
dock: using pocket #1 for the rest of the pipeline (poses in dock_out.pdbqt).
```

```bash
# (b) you already know the site (e.g. from AutoDockTools or a homologue): box by hand
molechestra all --structure systems/APO1/hydrolase.pdb --smiles "..." \
           --no-cofactor --center-on xyz \
           --center-xyz 12.437,-3.109,8.702 --box 22,22,22 \
           --system-name APO1c -o systems/APO1c     # fpocket never runs

# (c) a different ligand in the same pocket
molechestra all --structure systems/APO1/hydrolase.pdb --smiles "<OTHER_SMILES>" \
           --no-cofactor --center-on xyz --center-xyz 12.437,-3.109,8.702 \
           --box 22,22,22 --system-name APO2 -o systems/APO2

# (d) the SAME ligand on another protein -> it is not re-parameterised
molechestra all --structure systems/OTHER/prot.pdb --smiles "CC(=O)Oc1ccccc1C(=O)[O-]" \
           --no-cofactor --center-on pocket --system-name OTHER -o systems/OTHER
#   param: REUSED from the library (.../ligands/LIG-BSYNRYMUTXBXSQ-UHFFFAOYSA-M-qm1-gaff2-resp)
```

### If something goes wrong

| Symptom | What to do |
|---------|------------|
| `Zn with 3 His + 1 water (carbonic-anhydrase type)` | ZAFF has two centres and the crystal does not say whether the water is H₂O or OH⁻: `--zn-water h2o` or `--zn-water oh` (or `--keep-ions` for the non-bonded model) |
| `metal site with no bonded package: ...` | the site matches neither Fe4S4(Cys)4 nor a ZAFF centre (the reason is in the message): `--metal-sites mcpb` (bonded, with QM), `--keep-ions`, your own parameters, or `--ignore-het` |
| `the structure has metals or metal-containing groups that molechestra would discard: ZN x2` | a monoatomic ion: `--keep-ions` keeps it (Li/Merz 12-6 non-bonded model) or `--metal-sites mcpb` builds it bonded. If it is a cluster or prosthetic group (`SF4`, `HEM`…): `--cofactor-resname` with published or `molechestra mcpb` parameters. Or `--ignore-het` to run without it |
| `the cofactor HEM contains a metal (FE) and molechestra cannot parameterise it on its own` | GAFF has no types for metals: pass parameters with `--cofactor-lib`/`--cofactor-prep` + `--cofactor-frcmod`, or register them with `molechestra params --add` and use `--cofactor NAME` |
| `fpocket is not on the PATH` | `molechestra install` (it comes from conda-forge), or pass the box with `--center-on xyz` |
| `the ligand does not fit in box #N` | the box you asked for (or fpocket's) is smaller than the extended ligand: a larger `--box`, or raise `--pocket-pad` |
| `the protein has N chain gap(s)` | residues missing from the density: `--on-gaps model` (§4.2), or `--on-gaps ter` to treat them as separate chains |
| `--on-gaps model cannot close N internal gap(s)` | the gap is longer than `--max-gap`: raise it (and check the model), use `--on-gaps ter`, or another modelling tool |
| `the AM1-BCC charges ... this is not rounding` | the `--charge`/`--cofactor-charge` does not describe the molecule: check the protonation state |
| `--n-lig-copies N but the system does not have N sites` | one copy per site is only defined if there are N copies of the cofactor; otherwise prepare one system per site |
| `fpocket found no pocket` | check that the structure is not a fragment; or use `--center-on xyz` |
| pocket #1 is not the catalytic site | `--pockets 2`, `--review-pocket`, or `--center-on xyz` with your own coordinates |
| poor affinities (> −5 kcal/mol) in every pocket | the box may be small for the ligand: raise `--box` or `--pocket-pad` |
| `Vina failed with centre=... box=...` | the box falls outside the maps, or there is no receptor there: `molechestra pockets` to see valid centres |
| `placepose --select-by distance needs a reactive atom of the cofactor` | in apo mode the criterion is `affinity` (the default); do not ask for `distance` |
| you want to redo only the docking | `molechestra all --from dock -o systems/APO1 [flags]` |

---

## 5. Resuming / entering at an intermediate point

The subcommands are already independent (each one reads the previous stage's
output from disk). On top of that:

- **Stage range:** `molechestra all --from <stage> --to <stage>`.
- **`--skip-existing`**: skips stages whose outputs already exist and are valid.
- **`--force`**: recomputes even if there are previous outputs or state.
- **`state.json`** in the work dir records which stages completed and with which
  input/output hashes.

If a run fails, the message says at which stage and how to resume:

```
all: FAILED at stage 'tleap'. ...
all: resume with:  molechestra all --from tleap -o systems/P53110 [flags]
```

### Minimum preconditions per entry point

You can jump straight into a stage if its inputs are in the work dir:

| Entering at | Needs (in the work dir, unless passed as a flag) |
|-------------|---------------------------------------------------|
| `separate`  | `--structure` (CIF/PDB with protein + cofactor) |
| `protonate` | `protein_raw.pdb` (or `--protein`) |
| `ligprep`   | `--smiles` (`--refresh-struct`, `--no-struct-cache`) |
| `recprep`   | `protein_amber_H.pdb` + `cof_*.pdb` + `cof_chains.json` |
| `dock`      | `receptor.pdbqt`, `lig.pdbqt`, `center.json` |
| `param`     | `lig_ref.pdb` (or `--ref-pdb`) + the charge (`--charge`, or from `ligprep`) |
| `placepose` | `dock_out.pdbqt`, `dock_energies.json`, `LIG.mol2` |
| `assemble`  | `protein_amber.pdb`, `LIG_pose.pdb`, `cof_*.pdb`, cofactor map/prep |
| `tleap`     | `complex.pdb`, `LIG.lib`, `LIG.frcmod`, `--cofactor-prep/-lib` + `.frcmod` |
| `validate`  | `--prmtop` + `--inpcrd` (or the `SYS.*` files of the work dir) |
| `md-inputs` | *(nothing; it only writes files)* |
| `run`       | **only** `*.prmtop` + `*.inpcrd` in each system folder |
| `continue`  | a `*.prmtop` + a production `.rst` (of the work dir, or by path with `--prmtop`/`--rst`) |

**The key case — I already have `prmtop`/`inpcrd`:** you can go straight to
`md-inputs` and `run` without re-preparing anything upstream:

```bash
molechestra md-inputs -o systems/P53110 --prod-ns 50 --replicas 3 --engine sander
molechestra run --systems systems/P53110 --engine sander
```

### `md-inputs` options (with their defaults)

| Flag | Default | Effect |
|------|---------|--------|
| `--prod-ns`  | `50`     | ns of production → `nstlim = ns·1000/dt` (50 ns at 2 fs → 25,000,000) |
| `--replicas` | `3`      | number of replicas (heat→eq→md, each with its own `ig`) |
| `--ntpr`     | `1000`   | how often energies are printed to the `.out`, **in `md.in` only** |
| `--ntwr`     | `1000`   | how often the **restart** is written, **in `md.in` only** |
| `--ntwx`     | `1000`   | how often a trajectory **frame** is saved, **in `md.in` only** |
| `--ntwe`     | `1000`   | how often **energies** are written, **in `md.in` only** |
| `--engine`   | `pmemd.cuda` | MD engine (`sander` for CPU tests) |
| `--mini1-engine` | `auto` | engine for mini1: `auto` = CPU (`pmemd`/`sander`) when the engine is a GPU one, because SPFP does not resolve overlapping atoms; `same`; or a binary |
| `--seeds`    | `11111,22222,33333` | `ig` seeds per replica |
| `--no-clean` | *(CLEAN ON)* | by default the orchestrator cleans previous runs; with this flag it resumes |
| `--thermostat` | `langevin` | `langevin` (`ntt=3`) or `berendsen` (`ntt=1`, only to reproduce old runs) |
| `--gamma-ln` | `2.0` | Langevin collision frequency (ps⁻¹) |
| `--barostat` | `mc` | `mc` (Monte Carlo, `barostat=2`) or `berendsen` |
| `--temp` | `300` | production temperature (K) |
| `--dt` | `0.002` | integration step (ps); with `--hmr` it becomes `0.004` on its own |
| `--heat-ps` | `100` | heating length |
| `--eq-ps` | `500` | **total** equilibration length |
| `--eq-stages` | `5,2,1,0.5,0` | restraint weights of each equilibration stage |

The standard is **3 replicas × 50 ns**, but both are changed from the command
line. The ns are converted into steps (`nstlim`), which is the only thing that
changes in `md.in`; the replicas propagate to the orchestrator, each with its
own `ig`:

```bash
# 5 replicas of 100 ns
molechestra md-inputs -o systems/P53110 --prod-ns 100 --replicas 5

# a short test run, writing more often
molechestra md-inputs -o systems/P53110 --prod-ns 2 --replicas 1 --ntwx 500
```

`heat.in` and the `eq*.in` files keep their write frequencies at `500` and their
output does not grow with `--prod-ns`; their **length** is changed with
`--heat-ps` and `--eq-ps`.

#### The default protocol

Langevin (`ntt=3, gamma_ln=2.0`) with a Monte Carlo barostat (`barostat=2,
mcbarint=100`); equilibration in `eq1..eq5`, 100 ps each, restraints
`5→2→1→0.5→0`, the last one unrestrained; the `ig` seed goes into heat, into
each `eq*` and into `md.in`, different for every replica.

Berendsen **does not sample the canonical ensemble** (the *flying ice cube*
effect) and the published recommendation is to discontinue it; it is kept only
to repeat a run of the original protocol exactly:

```bash
molechestra md-inputs -o systems/X --thermostat berendsen --barostat berendsen \
                 --eq-stages 1
```

> The `.in` files in the root directory carry `ig=IG_PLACEHOLDER` and are **not
> meant to be run by hand**: the orchestrator copies them into `rep<N>/`
> substituting the seed. The title of each file says so.

#### `--hmr`: twice the sampling per GPU hour

`molechestra tleap --hmr` repartitions mass from heavy atoms to their hydrogens
(3.024 amu, conserving the total mass) with `cpptraj hmassrepartition`, which
skips the solvent. `md-inputs` detects the repartitioned topology by reading
`state.json` and sets `dt=0.004` with half the steps.

**Measured on a 91,290-atom system (an RTX 5080 workstation): 121.96 → 200.63
ns/day (1.64×).** The original is kept as `<SYS>.prmtop.pre-hmr` and `validate`
checks that the topology really is repartitioned.

> **`ntwx` is the flag that decides how much disk you use.** With the default of
> `1000` (one frame every 2 ps), 50 ns give 25,000 frames per replica: on a
> ~87,000-atom system that is ~26 GB per replica. Halving it to `500` doubles
> both numbers.

---

## 5.0 Choosing which chains to simulate (`--chains`)

An asymmetric unit usually carries several copies of the protein. Simulating all
of them multiplies the cost without adding anything, unless the active site sits
at an interface:

```bash
molechestra all --structure 3ZDN.cif --chains A ...     # chain A only
molechestra all --structure 3ZDN.cif --chains A,B ...   # the dimer
```

In 3ZDN (4 chains in the asymmetric unit) keeping chain A takes the system from
~300,000 to ~61,000 atoms, that is from ~17 h to ~4.5 h per replica.

The **cofactor is filtered by the same criterion**: keeping the cofactor of a
chain whose protein was discarded would leave it floating in water. If the
cofactor carries a different chain identifier, pass it with `--cofactor-chains`
(and then what you asked for by hand wins, with a warning if it does not add
up).

The filtering happens on the original file, so the `_chem_comp_bond` block of
the mmCIF — where the cofactor's bond orders come from — is preserved intact.

To decide how many chains you need, look at where the active-site residues come
from: in an imine reductase the site is at the dimer interface and you need
both; in a monoamine oxidase it is inside a monomer.

## 5.1 Several substrates at once (`batch`)

One protein with N substrates — a series of analogues, the two enantiomers of a
racemate, a small screen — does not need N commands. You list them in a **`.smi`**
file (the standard format: SMILES, space, name) and run a single command:

```
# substrates.smi
[nH]1c2ccccc2[N@]3[C@@H]1CS[C@@H]3CS    RR
[nH]1c2ccccc2[N@]3[C@H]1CS[C@H]3CS      SS
CC(=O)Oc1ccccc1C(=O)[O-]                aspirin
```

```bash
molechestra batch --smiles-file substrates.smi \
  --structure 3ZDN_A.cif \
  --cofactor-resname FAD --cof-reactive N5 --center-atom N5 \
  --lig-reactive C7 --on-gaps ter \
  -o systems --run
```

It prepares one system per substrate in `systems/<name>` and, with `--run`, runs
the MD jobs **one after another**. The name is optional (missing names are
numbered `s01`, `s02`…) and `#` starts a comment.

| Flag | What for |
|------|----------|
| `--smiles-file FILE` | the `.smi` with the substrates (required) |
| `--from` / `--to` | stage range, as in `all` |
| `--run` | once the preparation is done, run the MD jobs in series |
| `--continue-on-error` | if one substrate fails, carry on with the rest |
| `--proteins-dir DIR` / `--proteins-file TSV` | several proteins (pool, reverse docking): N × M systems |
| `--control SUBSTRATE` | with several proteins: affinity relative to a control ligand |

#### Several proteins: enzyme pools and reverse docking

With `--proteins-dir` or `--proteins-file`, `batch` crosses **N proteins × M
substrates**. Reverse docking is the case of one substrate against a panel of
enzymes.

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
  and values. `--continue-on-error` applies per pair and per protein.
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

Three things that make it different from a bash `for` loop:

- **It validates every SMILES before starting.** A typo in substrate 7 is found
  at second 0, not after three hours of `sqm`. If one does not parse, it aborts
  without having created a single folder and tells you which ones.
- **It warns if two substrates are the same molecule** (same InChIKey written
  differently), which means paying for the same MD twice.
- **The MD jobs run in series on purpose.** A GPU is not shared: two runs in
  parallel each go at half speed and compete for memory. Each system uses its
  own `run_replicas.sh`, so they can have different replica counts or different
  lengths.

At the end it prints what happened to each substrate and the concrete commands
to carry on.

> `molechestra run --systems A B C` also runs in series: the orchestrator walks the
> folders one by one. `batch --run` is the same thing chained to the
> preparation.

#### A whole library on the GPU (`--gpu-screen`)

The default docking engine is AutoDock Vina on the CPU (`--dock-engine
vina-cpu`): it is the one the project's docking validation was done with.
`--dock-engine vina-gpu` uses the AutoDock-Vina-GPU 2.1 binary instead, which is
much faster but has to be compiled by hand and has **not** been re-validated
(MANUAL.md, "The docking engine").

Docking thousands of ligands one process at a time wastes most of that GPU:
every process rebuilds the receptor grids and reloads the OpenCL context.
`--gpu-screen` prepares every substrate up to `recprep`, docks them in **one
invocation of the binary per batch**, and then carries on from `dock` as usual:

```bash
molechestra batch --smiles-file library.smi --structure prot.cif \
    --cofactor-resname FAD --cof-reactive N5 --center-atom N5 \
    --dock-engine vina-gpu --gpu-screen \
    --box 20,20,20 --dock-preset screen \
    -o screening --to dock --continue-on-error
```

| Flag | Default | What for |
|------|---------|----------|
| `--gpu-screen` | off | dock the library in groups (opt-in) |
| `--gpu-batch-size` | `200` (chosen, not measured) | ligands per invocation; the binary writes the poses only at the end, so a batch that dies is lost |
| `--gpu-mem-limit` | the machine's `MemAvailable` | host RAM budget in MiB; each invocation's peak is measured with GNU `/usr/bin/time -v` and later batches shrink to fit |

What to know before using it:

- **Inside one invocation the ligands share the random stream**, so a pose
  docked in a batch is not bit-identical to the same ligand docked alone with
  the same `--seed`. The size of that difference was measured on one system and
  one ligand only (±0.02 kcal/mol, n = 12); every batch leaves a
  `manifest.json` so a result can be attributed.
- **Everything in a batch shares one receptor, one centre and one box**:
  different boxes, receptors or `--pockets 2` abort with instructions (fix the
  box for everybody with `--box X,Y,Z`), and `--proteins-file`/`--proteins-dir`
  is refused (run one `batch --gpu-screen` per protein).
- **A ligand that cannot go into a batch is not lost** (at the compiled
  kernel's limits, `MAX_NUM_OF_ATOMS 130` / `MAX_NUM_OF_LIG_TORSION 48`, or
  with a ring the engine cannot read): it is named
  before anything runs and the `dock` stage docks it on its own.
- A grouped pose is reused only if the receptor, box, parameters, binary,
  kernels, seed, **the ligand itself** and the batch composition are the same;
  `--force` re-docks.

## 5.2 Stopping after the docking and choosing the pose by hand

The automatic criterion (`--select-by distance`) picks the pose that leaves the
ligand's reactive atom closest to the cofactor. It works as a default, but it
does not replace looking at the poses: it is a single distance, with no angle
and no contacts.

To work in two steps, cut the pipeline at `dock`:

```bash
# 1) dock everything and stop
molechestra batch --smiles-file substrates.smi --structure 3ZDN_A.cif \
  --cofactor-resname FAD --center-atom N5 --to dock -o systems
```

The poses are left in `<system>/dock_out.pdbqt` and their energies in
`dock_energies.json`. Look at them at your leisure in PyMOL, Chimera or whatever
you use.

```bash
# 2) carry on with the one you chose, per substrate
molechestra all --from placepose -o systems/RR --use-pose 3 \
  --lig-reactive C7 --cof-reactive N5 [other flags]
```

`--use-pose N` fixes the pose without asking and without applying the automatic
criterion; it is recorded in `pose_table.json` and in the log. It is the
non-interactive version of `--review-pose`, which shows the table and waits for
you to choose — and which therefore needs a person sitting at the terminal,
something that is useless inside a script.

If you do not pass `--use-pose`, the automatic criterion rules, so the two-step
flow is also useful simply to audit what the program chose before spending hours
of GPU time.

## 6. Cofactors

### 6.0 You do not have to find parameters: `param` computes them

If a system carries a cofactor and you do **not** pass it a `.prep`/`.lib` (and
there is no published set for it), the `param` stage parameterises it on its
own: GAFF2 types with `antechamber` and RESP HF/6-31G(d) charges with Psi4 +
`resp` (AM1-BCC/ABCG2 with `--am1bcc`, or as a fallback when Psi4 is missing).
It is stored in the library and **reused next time** without recomputing
(`--refresh-params` forces it).

What matters is where the chemistry comes from. A crystallographic cofactor
arrives **without hydrogens and without bond orders**; if you let them be
guessed from the geometry you get a different molecule (with the NADPH of 5G6R,
Open Babel returns the **oxidised** form: an sp2 C4N with 1 H instead of sp3
with 2 — precisely the carbon that transfers the hydride). So the bond orders
are read from the `_chem_comp_bond` block that the RCSB mmCIF itself carries,
the hydrogens and formal charges come from valence rules at physiological pH,
and `antechamber` is handed a `.mol2` that already has them (`-j 5`).

Useful flags:

| Flag | What for |
|------|----------|
| `--cofactor-charge N` | fix the formal charge instead of deducing it (NADPH = −4) |
| `--refresh-params` | recompute even if it is in the library |
| `--no-cofactor-param` | do not parameterise the cofactor (you will pass the parameters yourself) |
| `--no-param-cache` | ignore the library for this run |

> **Quality:** these are computed parameters (GAFF2 + RESP), not published ones.
> If a literature set exists for your cofactor (§6.4), prefer it. The level of
> theory is recorded in the entry's `meta.json`.

### 6.1 Passing ready-made parameters (they still take priority)

To use published parameters, `molechestra` needs: a `.prep`(+`.frcmod`) *or* a
`.lib`(+`.frcmod`), the residue name inside the `.prep`/`.lib`
(`--cofactor-lib-resname`), a structure→prep name map (`--cofactor-map`,
identity if omitted), the charge and the centre/reactive atom. See
`molechestra/cofactors/README.md`.

The reference NADPH (residue `NPH`, Ryde, −4) serves as a template:
`nadph.map` is **verified**; `nadph.prep`/`nadph.frcmod` are **documented
placeholders** (if they ever reach `tleap`, molechestra **aborts** instead of
producing a physically meaningless system). Ryde's real parameters ship with
the package: `--cofactor nadph-ryde` (§6.4).

### 6.2 Parameter library: parameterise ONCE

Parameterising is the expensive part of the `param` stage (the Psi4 ESP for the
RESP fit, or `sqm` with `--am1bcc`). Every ligand that gets parameterised is
stored in the **cofactor folder**, and the next time it shows up — in this or in
another system — it is **reused**:

```
param: REUSED from the library (.../cofactors/ligands/LIG-<InChIKey>-qp1-gaff2-resp)
```

- The key identifies **the molecule, not the file**: `InChIKey` (RDKit) + formal
  charge + force field and charge level (`gaff2-resp`, `gaff2-abcg2`…) +
  `--resname`. If any of those changes, it is re-parameterised (they are
  different parameters).
- It stores `.mol2` + `.frcmod` + `.lib` + `meta.json` (SMILES, charge, atom
  names, date).
- Location (by priority): `--params-dir DIR` → `$MOLECHESTRA_PARAMS_DIR` →
  `molechestra/cofactors/` (if writable) → `~/.molechestra/cofactors`.
  The former name `MDPREP_PARAMS_DIR` (like every `MDPREP_*` variable) is
  still read, with a deprecation warning.
- `--no-param-cache` ignores it completely; `--refresh-params` re-parameterises
  and overwrites the entry.

### 6.3 The ligand geometry is stored too (SMILES → 3D)

The ligand **always** comes in through `--smiles`: the `ligprep` stage converts
it to 3D with RDKit (`ETKDGv3` + MMFF, fixed seed) and writes `lig.sdf`,
`lig_ref.pdb` (the reference for `antechamber`) and `lig.pdbqt` (meeko, for
Vina).

That conversion is also stored, under the molecule's **InChIKey**:

```
ligprep: geometry REUSED from the library (.../structures/FYHW...-N-s42)
ligprep: generated on 2026-09-10T00:01:35 | formal charge = +0 | atoms (with H) = 28
         | RDKit/meeko are not re-run. To regenerate: --refresh-struct
```

It is stored for two reasons, and the second matters more than the time saved:

1. RDKit and meeko are not run again;
2. **the atom names stay fixed**. `ligprep` is what assigns them (`C1`, `C2`,
   `N1`…) and every later stage carries them along, so reusing the geometry
   guarantees that the same ligand enters every system of the project in the
   same way.

Since the key is the InChIKey and not the text, the same ligand written
differently lands on the same entry (and molechestra says so):

```
ligprep: the stored SMILES is written differently (CN1CCc2c(c3ccccc3[nH]2)C1)
         but it is the same molecule (same InChIKey), so the geometry and the
         atom names are the same.
```

You can preload a project's ligands in one go, without running the pipeline:

```bash
molechestra params --add-ligand "CN1CCc2c(c3ccccc3[nH]2)C1"
molechestra params            # lists them alongside parameters and cofactors
```

| Flag | What for |
|------|----------|
| `--refresh-struct` | regenerate the geometry even if it is stored (and overwrite it) |
| `--no-struct-cache` | ignore the geometry library for this run |
| `--seed N` | another embedding seed → another conformer → another entry |

> The geometry does **not** depend on `--resname` or on the force field (the
> `lig_ref.pdb` always comes out as `LIG` and `antechamber` renames it with
> `-rn`), so the key does not carry them: it is `<InChIKey>-s<seed>`. The
> parameters, on the other hand, depend on both, which is why §6.2 uses a
> different key.

**Cofactors with their own parameters** are registered once and then used by
name, instead of repeating four flags:

```bash
molechestra params --add nadph \
  --cofactor-prep   path/nadph.prep \
  --cofactor-frcmod path/nadph.frcmod \
  --cofactor-map    molechestra/cofactors/nadph.map \
  --cofactor-lib-resname NPH --cofactor-charge -4 --cof-reactive C4N

molechestra all --cofactor nadph --cofactor-resname NDP ...   # nothing to repeat now
molechestra params --list          # stored ligands + registered cofactors
molechestra params --remove nadph
```

Whatever you pass on the command line **always wins** over what the library
carries.

---

## 6.4 Published parameters that ship with the package

`molechestra/cofactors/published/` carries cofactor parameter sets **taken from
outside** (the AMBER Parameter Database, each set with its own paper), usable
with `--cofactor <name>` without registering anything. Not everything in that
folder is of that kind: in `metal/` some packages are taken from outside and the
[Fe2S2]/[Fe3S4] ones were derived here (§4.4), `ligands/` keeps published
charges with atom types and `frcmod` regenerated here, and `residues/` was
computed by molechestra (§6.6.1). The cofactor sets:

```bash
molechestra params --list                      # lists them with their citation and their traps
molechestra all --cofactor nadph-ryde ...      # use them
```

| Name | Species | unit | atoms | charge | Charges |
|------|---------|------|-------|--------|---------|
| `nadph-ryde` ⭐ | NADPH | `NPH` | 74 | −4 | RESP / RHF/6-31G\* |
| `nadp-ryde` ⭐ | NADP⁺ | `NPD` | 73 | −3 | RESP / RHF/6-31G\* |
| `nadh-ryde` ⭐ | NADH | `NAH` | 71 | −2 | RESP / RHF/6-31G\* |
| `nad-ryde` ⭐ | NAD⁺ | `NAD` | 70 | −1 | RESP / RHF/6-31G\* |
| `nadh-walker` | NADH | `NAD` | 71 | −2 | RESP + CHARMM bonded terms |
| `nad-walker` | NAD⁺ | `NDP` | 70 | −1 | RESP + CHARMM bonded terms |
| `fmn-suhnel` | FMN | `FMN` | 50 | −2 | RESP (parm94) |
| `fadh-stuchebrukhov` | FADH⁻ | `FAD` | 85 | −1 | **withdrawn**: the species is −3 (F119) |
| `nadph-gready` | NADPH | `NRP` | 75 | −3 | **not usable** (non-integer charges) |

⭐ = recommended. All from the [AMBER Parameter Database of the Bryce
group](http://amber.manchester.ac.uk/) (HTTP only, no HTTPS), downloaded on
2026-09-11. The atom counts and charges are **verified by counting and summing**,
not read off the header.

**`nadph-ryde` is a drop-in replacement for what molechestra generates**: the `NPH`
unit has exactly 74 atoms and charge −4, the same species as the NADPH that
molechestra parameterises, with published RESP charges and the bonded terms of the
nicotinamide taken from the literature instead of filled in by `parmchk2`.

> ⚠️ **Two naming traps, both verified:** the `FADH-.lib` defines a unit called
> `FAD` that is **not** oxidised FAD (it is FADH⁻, 85 atoms, −1); and in
> Walker's set the unit names are **swapped** with respect to the PDB codes
> (`NADH.lib` → unit `NAD`, `NAD+.lib` → unit `NDP`).
> For **FAD (oxidised or reduced) there are no usable published parameters**: there, molechestra's own RESP is used.
>
> The full provenance, the level of theory, the comparison against what molechestra
> computes and the citations are in
> [`molechestra/cofactors/published/README.md`](molechestra/cofactors/published/README.md).

### 6.5 The same cofactor under another name is not re-parameterised

`cofactor_aliases.py` holds the table of species of the RCSB Chemical Component
Dictionary with all their aliases. If the species is already in the library
under another residue name, `param` **adjusts the name in the `.lib`/`.mol2`**
instead of parameterising it again:

```
params: the cofactor is in the library as 'ndp-qm4-gaff2-resp-n74' (NDP) and this
        run calls it 'NPH'. It is the same species (NDP = NADPH | C21 H30 N7
        O17 P3 | expected charge at pH 7: -4 | usual reactive atom: C4N), so it
        is REUSED with its residue name adjusted; it is not parameterised again.
param: cofactor residue name adjusted NDP -> NPH in NPH.lib, NPH.mol2
```

To be reused, **charge + force field + number of atoms** must match, on top of
being the same species by InChIKey. That is what prevents crossing the pairs
that are written almost identically: `NAD`/`NAI` (NAD⁺/NADH), `NAP`/`NDP`
(NADP⁺/NADPH), `FAD`/`FDA` (oxidised/reduced), `FMN`/`FNR`. The comparison uses
the **full InChIKey**, not its prefix: `FAD` and `FAS` (arabino-FAD) share the
first 14 characters.

```bash
molechestra params --list --cofactor-names     # the whole table
```

`param` also **warns** if the deduced charge is not the expected one for that
species, or if the reactive atom is not the usual one (the default `C4N` belongs
to NADPH; on a flavin it is `N5`).

---

## 6.6 Modified amino acids in the chain

A non-standard residue in the chain (the LLP of a transaminase, the MIO of a
PAL, the KCX of a β-lactamase, phosphorylated SEP/TPO, the oxidised Cys of an
NHase) comes in the PDB as a `HETATM`. Discarding it would leave a **hole in the
middle of the active site**, so these are detected and kept.

Detection: `_chem_comp.type` = *peptide linking* in the mmCIF, or the catalogue
in `modres.py` (32 residues), or a real peptide bond with a neighbour.

| Policy | Residues | What it does |
|---|---|---|
| `amber` | SEP, TPO, PTR, NEP, ALY, HYP, MSE (with `--mse keep`), CRO/CR2/CRF/NRQ/CRQ | loads `leaprc.phosaa14SB` / `ff14SB_modAA` / `xFPchromophores` |
| `convert` | MSE | → MET (SE→SD) |
| `revert` | CME, CSX | → parent residue (crystallisation artefacts) |
| `parameterise` | LLP, KCX, MDO, CSO, CSD, OCS, CSS, TPQ, FGL, DDZ, MLY, M3L, CGU, TYS, SNC, PCA | non-standard residue recipe (below) |
| `manual` | SEC | aborts: GAFF2 has no selenium |

```bash
molechestra params --modres            # the catalogue with its variants and its literature
```

### The parameterisation recipe

Crystal residue plus ACE/NME caps built from the atoms of the real neighbours →
chemistry from `_chem_comp_bond` plus the protonation variant from the catalogue
→ `antechamber` GAFF2 + RESP charges (ABCG2 with `--am1bcc`) → **backbone
retyped to ff14SB** (N, H, CA, HA, C, O with the parent's types and charges,
read from `amino12.lib`) → **filtered** `parmchk2` → `tleap` with head/tail →
library (`<library>/residues/`).

Two details of the recipe, verified against AmberTools 26:

- **The `parmchk2` frcmod has to be filtered.** It also writes the pure ff14SB
  terms with GAFF2 values; loaded after ff14SB it would redefine the peptide
  bond of the **whole** protein (C–N: 490 kcal/mol 1.335 Å → 317 and 1.397 Å)
  without anything failing. Only the terms with at least one GAFF type are kept.
- **The cap methyls are typed `CX`, not `CT`**: they are the CA of the real
  neighbour. With `CT`, `parmchk2` would generate `CT-C-ns` and tleap would then
  look for `CX-C-ns` and abort.

The library key carries the **recipe version** (`-r2`): if the recipe changes,
what was stored with the previous one is not reused.

### Protonation states and escape hatches

```bash
--modres-variant LLP=tipo-II      # the PLP one depends on the fold
--res-state A:338=S1P             # monoanionic phosphoserine (AMBER library)
--modres-revert A:69              # take it back to the parent (this changes the chemistry)
--modres-keep CME                 # keep one that is reverted by default
--modres-frcmod LLP=mine.frcmod   # your own torsions, loaded AFTERWARDS
```

It aborts, with the ways out in the message, if the residue is **incomplete** in
the structure or if the input carries no `_chem_comp_bond` (you fed it a
`.pdb`).

Verified on 8 real systems (LLP, SEP+TPO, MIO, KCX, the GFP chromophore,
CSD+CSO, TPQ): details in PROJECT.md §12.12.

---

## 6.6.1 The residues already come parameterised

`molechestra/cofactors/published/residues/` ships **8 already parameterised
residues**: `LLP`, `KCX`, `MDO`, `CSO`, `CSD`, `TPQ` and two covalent `FHI`
adducts (1VAO and 3D2H, which are different molecules). With those, a system
with Lys-PLP is prepared in **0.6 s** instead of minutes of `antechamber`.

You do not have to ask for anything: `param` looks there first and in the local
library afterwards. They are listed by `molechestra params --list`, which marks the
ones that have a published set of higher quality.

**Every entry has a precision level and the highest available one is used**:

| level | charges | cost |
|---|---|---|
| `resp` | two-stage RESP on the **HF/6-31G(d)** ESP — the level of ff14SB | minutes to hours |
| `abcg2` | AM1-BCC/ABCG2 on GAFF2 — the **fallback** | seconds |

**RESP is the default** for everything molechestra parameterises: the **ligand**, the
**cofactor** without published parameters, and the modified residues. If nothing
is stored at the `resp` level, it is computed (ligand ~20 s; NADPH 12 min, once).
Without Psi4, or if the calculation fails, it carries on with the fallback,
warning and without aborting. `--am1bcc` deliberately stays with AM1-BCC/ABCG2.
Psi4 (LGPL, free) lives in a separate env created by `molechestra install`:

```bash
conda create -y -n molechestra-qm -c conda-forge psi4        # or 'molechestra install'
molechestra doctor                                           # says whether RESP is available
```

Psi4 computes the ESP; the RESP fit is done by AmberTools' `respgen` and `resp`,
which are the programs the AMBER charges were derived with. Validated against
ACE-ALA-NME: the charge of the methyl group agrees with ff14SB to 0.0001 e
(PROJECT.md §5.18).

> Careful: **these are not literature parameters**, molechestra computed them (GAFF2
> + RESP or ABCG2 + ff14SB backbone). The full recipe, the provenance of each
> one and the literature review of the alternatives are in that folder's README,
> which you should read before publishing energies. For `LLP` **a better set
> exists** (Chen 2022, HF/6-31G\*), in Xplor/NAMD format.

For `KCX`, `MDO`, `TPQ` and `FHI` there is nothing published. The `resp` level
is already that of ff14SB itself (two-stage RESP on the HF/6-31G(d) ESP); if you
also want ff14SB **atom types** instead of GAFF2, the tool is **PyRED** (R.E.D.
Server Development), and its `frcmod` goes in with `--modres-frcmod`
(PROJECT.md §5.17).

Maintenance: `molechestra params --publish-residues [KEY...]` copies what was
parameterised locally into that folder and rebuilds its `index.json`.

---

## 6.7 Saying what the reaction is (`--reaction`)

By hand, the reactive geometry is five separate flags, and `--lig-reactive`
wants the **name** of the ligand atom, which does not exist until `ligprep`
names the atoms. `--reaction` describes the chemistry and the rest follows:

```bash
molechestra all --structure 5G6R.cif --cofactor-resname NDP   --smiles "C1=[NH+]CCc2c1[nH]c1ccccc21" --reaction imine-reduction -o systems/X
```

```
separate: from --reaction imine-reduction these follow automatically: --cof-reactive C4N;
          --center-atom C4N; --lig-reactive 0 (SMARTS [CX3]=[NX3+,NX2])
```

It resolves the cofactor atom (according to the species), **the one that centres
the box**, the ligand one (by SMARTS), the catalytic residue and the NAC
criterion with its citation, which `analyze` applies and `methods` writes.
Anything explicit wins.

Eleven reactions: `imine-reduction`, `ketoreduction`, `ene-reduction`,
`amine-oxidation-flavin`, `transamination`, `ser-hydrolase`, `cys-nucleophile`,
`amine-oxidation-tpq`, `ammonia-lyase-mio`, `hydrolase-kcx`,
`nitrile-hydratase` (with aliases: `ired`, `kred`, `oye`, `mao`, `ata`,
`lipase`…).

```bash
molechestra params --reactions         # atoms, thresholds and the reference for each criterion
```

**It does not guess.** It aborts if the SMARTS matches several atoms (the
substrate of 3ZDN has two carbons α to nitrogen), if there are several candidate
catalytic residues (`--catalytic-residue TYR=A:152`) or if the redox state does
not add up (`imine-reduction` with NAP, which is oxidised NADP⁺).

A useful side effect: when the criterion is against a **residue** rather than a
cofactor (lipases, nitrilases), `--select-by distance` also works in **apo
mode**, instead of relying on the Vina score, which does not distinguish the
productive mode.

**Verified**: it reproduces exactly the atoms that had been set by hand in the
two reference systems — 5G6R (`C4N` plus the iminium C1, control distance
3.60 Å) and 3ZDN (`N5` plus `C7`, 3.24 Å).

---

## 6.8 Covalently bound cofactors (`covalent.py`)

8α-histidyl / 8α-cysteinyl / 6-S-cysteinyl flavins, bicovalent ones, lipoyl-Lys,
biotinyl-Lys, phosphopantetheine-Ser. They are detected **from the mmCIF's
`_struct_conn`**, never from the geometry (a short contact is not a bond).

```bash
molechestra params --covalent          # the catalogue of known linkages
```

**Design decision: a single unit.** A covalent bond between two tleap units can
be made with `bond` (like disulfides), but then the parameters of the crossing
do not exist and `parmchk2` **cannot generate them**, because it never sees the
two molecules together. molechestra builds **one unit** with the residue and the
cofactor: the crossing stays inside the molecule, the charges are computed on
the real species and the crossing parameters come out by themselves. It goes
through the same machinery as a modified amino acid (§6.6).

Consequences: the cofactor is no longer extracted to `cof_<chain>.pdb`, and the
`analyze` masks are those of the adduct (`FHI@N5`, not `FAD@N5`). Box centring
still works: the reactive atom lives inside the protein.

### Two details that matter

**The tautomer has to be shifted.** The His `_chem_comp_bond` carries a fixed
tautomer (`ND1=CE1`, H on NE2). If the cofactor binds to **ND1**, that nitrogen
ends up with four bonds and the valence rules read it as an imidazolium: in 3D2H
the adduct would end up with charge **−1 instead of −2** without anything
failing. When a nitrogen of the imidazole is substituted the tautomer shifts,
and molechestra does that (it holds for any N=C–N amidine motif: His, adenine, Arg).

**Charges, on the crystal geometry.** From 90 atoms upwards there is no gas
phase optimisation before computing charges: in vacuum the FAD phosphates fold
onto the molecule looking for hydrogen bonds that do not exist in the protein.
Measured on the 1VAO adduct (111 atoms): the optimisation went down by
**31 kcal/mol** and was still running at **45 min**; the single point takes
**4 s**. Flag: `--modres-sqm-maxcyc`.

### Bicovalent

If the cofactor is bound to two residues (in 3D2H, His104 through the 8α and
Cys166 through C6), both bonds are modelled: the cofactor is fused with the
first one (`FBC`), the second stays as a separate unit (`CYF`) joined with
`bond`, and the crossing parameters come from a molecule that contains both.

Verified with 1VAO (FAD–His through NE2: charge −2.0000, `na–c3` bond 1.464 Å,
5 angles and 13 dihedrals) and bicovalent 3D2H (FBC −2.0000, CYF 0.0000,
`ca–ss` bond 1.785 Å from GAFF2 against 1.761 Å in the crystal). Details in
PROJECT.md §12.13.

---

## 7. Post-MD analysis (`analyze`)

Outside the `all` chain: you run it once the replicas have finished.

```bash
molechestra analyze -o systems/3ZDN_RR                       # all 7 analyses
molechestra analyze -o systems/3ZDN_RR --analyses rmsd,dist  # only some
molechestra analyze -o systems/3ZDN_RR --stride 5            # 1 frame out of 5
molechestra analyze -o systems/3ZDN_RR --site-radius 6       # a wider site
molechestra analyze -o systems/3ZDN_RR --analyses all,mmgbsa # + MM/GBSA
```

With no further arguments it detects on its own: the `.prmtop`, the `rep*/md.nc`
trajectories, the ligand and cofactor residue names, **the reactive atoms the
system was prepared with** (from `state.json`) and the RMSD reference
(`mini3.rst`).

| `--analyses` | What it computes |
|---|---|
| `rmsd` | receptor (backbone, **with** fitting) + ligand and cofactor (**without** fitting, in the protein frame) + complex + radius of gyration + **the ligand referred to the binding site** (`--site-radius`, 5 Å by default) |
| `rmsf` | per-residue fluctuation (CA) with respect to the **average** structure |
| `pca` | covariance of the CAs, eigenvalues, % of variance over the TOTAL variance, per-frame projections (`pca_projection.dat`, which the PC1–PC2 landscape is plotted from) and the modes in NMD format for VMD/NMWiz |
| `cluster` | ligand binding modes (by default `nofit`, hieragglo; the algorithm is chosen, see below) + a representative PDB; `--cluster-backbone` adds the protein one |
| `dist` | reactive distance + % of the time below `--nac-cutoff` (4.0 Å) |
| `hbonds` | ligand↔protein and cofactor↔protein hydrogen bonds; donors and acceptors are N and O **by element**, so atom names from any parameter set work |
| `contacts` | residues within 4.5 Å of the ligand |
| `mmgbsa` | **outside `all`**: MM/GBSA with MMPBSA.py. See below |

**The masks are not hand-written**: they are deduced from the `prmtop` by
reading `RESIDUE_LABEL`, so it works the same on a monomer, on a dimer (one RMSD
per chain) or with several copies of the cofactor (one reactive distance per
copy).

**The expensive step is cached.** Stripping the solvent (95 % of the atoms) is
done once and kept in `analysis/rep*_strip.nc`; asking for another analysis
afterwards does not re-read the full `.nc` files. `--force` redoes everything.
The cache records what it was built from (trajectory chunks, topology,
reference and the options that change it) and is redone on its own when any of
that changes.

### What each analysis is measured on

The defaults are the ones every published number of this pipeline was measured
with; each is now a flag (all of them in MANUAL.md, `analyze` options):

| Flag | Default | What it changes |
|------|---------|-----------------|
| `--keep-water` | strip water + box ions | `all` keeps every water; `N` keeps the `N` molecules closest to `--keep-water-mask` (different molecules each frame). For the cpptraj analyses that need the solvent (`watershell`, water bridges, `gist`…); refused with MM/GBSA |
| `--autoimage-anchor` | `auto` | where `autoimage` is centred: cpptraj's default for one soluble chain, a **measured** central residue for a dimer or a bilayer; or `none` / a mask |
| `--fit-mask` | `backbone` (`@CA,C,N`) | the atoms of **every** fit (RMSD, site RMSD, RMSF, PCA, clustering) |
| `--rmsf-mask` / `--pca-mask` | `ca` | the atoms of the fluctuation and of the covariance matrix |
| `--rmsd-atoms` / `--contact-atoms` | `heavy` (`!@/H`, by element) | RMSD without fitting; what counts as a contact |
| `--no-fit-mass` | fits mass-weighted | turns the weighting off in every fit (it changes the numbers) |
| `--rmsd-ref` | `start` | also `average`, `first` or `previous` |
| `--extra-ref FILE` | — | a crystal (or any structure) as one more RMSD series |

`--start-frame`, `--stop-frame` and `--stride` count over **the whole
replica**, also when the production came in chunks (`--chunk-ns`).

### Choosing the clustering

By default `cluster` runs cpptraj's own default, hierarchical agglomerative
with average linkage on the ligand's heavy atoms, without fitting. Ask for
another with `--cluster-algorithm`:

| Algorithm | What it does | Its own options |
|-----------|--------------|-----------------|
| `hieragglo` *(default)* | always returns the number you ask for | `--clusters` or `--cluster-epsilon`, `--cluster-linkage` |
| `kmeans` | cheapest on long trajectories | `--clusters` (mandatory), `--cluster-kseed`, `--cluster-maxit` |
| `dbscan` | finds how many clusters there are and labels the rest as noise | `--cluster-minpoints` + `--cluster-epsilon` (choose them first with `--cluster-kdist`) |
| `dpeaks` | density peaks (Rodriguez & Laio) | `--cluster-epsilon`, then `--cluster-choosepoints` |

A parameter of another algorithm **aborts** (cpptraj would ignore it silently).
`--cluster-metric` takes `rms`, `srmsd` (symmetry-corrected), `dme` or `qrmsd`;
the last two cannot tell *where* a ligand sits, so they abort unless you ask for
`--cluster-fit fit`. Random sieving gets a fixed seed (`--cluster-sieve-seed
42`), and `--cluster-silhouette`, `--cluster-pop-vs-time` and
`--cluster-avgout` add diagnostics.

**What it leaves** in `<output>/analysis/`:

```
report.html             the summary with the figures inside  <- to send
SUMMARY.md              report with all the tables   <- this is what you read
summary.json            the same thing, for scripting
site.dat                binding-site residues (cached)
data/*.dat              raw series
data/block_averaging.dat  error vs block size (the error figure)
cpptraj/*.in  *.log     one script per step, re-runnable by hand
clusters_lig/lig.c*.pdb one PDB per binding mode
rep*_strip.nc           solvent-free trajectories (cached)
strip.prmtop            solvent-free topology
```

Implementation details that matter:

- **`autoimage` before `strip`**: if the solute crossed the box edge it has to
  be reassembled with the box information, which is lost once the water is
  thrown away. In a dimer or a bilayer it is anchored on a measured central
  residue (written to `analysis/data/anchor.dat`), as cpptraj's manual advises.
- **The `.dat` files are read in Python, not with `awk`**: with an `es_*`
  locale, `awk` reads the comma as a decimal separator and truncates the values.
  The scripts also force `LC_ALL=C`.
- **The cpptraj log is inspected**: cpptraj returns exit 0 even when an action
  fails, so a badly written mask would leave an empty `.dat` and the analysis
  would "finish fine". It is stopped with an error that says which mask failed.
  The tables cpptraj says it wrote are read too: a `nan` aborts, and so does a
  negative value where it cannot be true (`rms`, `radgyr`, `atomicfluct`,
  `distance`, `molsurf`…, where a failed action leaves `-1.0000`); a table of
  all zeros is a warning.
- **The PCA variance percentage is normalised by the TOTAL variance** (the trace
  of the covariance, obtained as Σ RMSF² over the same atoms; the identity was
  verified numerically against cpptraj). `diagmatrix vecs N` only returns N of
  the 3·N_atoms eigenvalues, and normalising by their sum would give ~100 % of
  explained variance with 3 modes out of 1434, which is false.
- AMBER's eigenvalue file starts with the **average coordinates**; the
  eigenvalues come after each `****`. Reading the first numbers of the file
  returns coordinates (~50 Å), not eigenvalues.

### MM/GBSA (`--analyses mmgbsa`, outside `all`)

You have to ask for it by name because it is expensive (it runs `sander` on
every frame) and because it is the easiest method in the field to cite wrongly.
**It is not a binding free energy**: no entropy term, implicit solvent and no
waters in the site. The absolute value is not quoted; it is only good for
comparing similar ligands with the same protocol and error bar. The five caveats
are printed next to the number in the report.

What molechestra gets right and usually goes wrong by hand: the Born radii are tied
to `--igb` (tleap leaves `mbondi`, which is the igb=1 one, and using it with
igb=2 gives a different energy without failing), the box is removed from the
topology (otherwise GB aborts with *"incompatible with periodic boundary
conditions"*), the receptor includes the cofactor, it runs **once per replica**,
and the error is recomputed with block averaging because MMPBSA.py's
`Std. Err. of Mean` assumes independent frames. The cache records which
parameters were used: changing `--igb` recomputes instead of reusing.

### The HTML report

`analysis/report.html`: the same `SUMMARY.md` with **six embedded figures** as
`data:` URIs. A single self-contained file that opens with a double click and
can be e-mailed. The most informative figure is **distance against angle**: it
shows at a glance how many frames satisfy both conditions of the NAC criterion
and how many the distance alone was over-counting. matplotlib is optional
(without it the report comes out with tables and a note); `--no-html` skips it.

### Error bars, always

You do not have to ask for them: an average without an error bar cannot be
compared with anything. Three different things are computed, all of them by
post-processing the `.dat` files (the trajectory is not touched again):

- **Between replicas**: mean with a Student 95 % CI (with 3 replicas,
  t = 4.303) and a percentile bootstrap with a **fixed seed**, plus the CV. This
  is the error that matters when comparing two systems.
- **Within each replica** (*block averaging*): the statistical inefficiency `g`
  and the **effective** number of samples `n/g`. The frames of an MD run are
  correlated: 5000 frames are not 5000 data points. The curve is left in
  `data/block_averaging.dat`.
- **Cosine content** of the PCs (Hess 2000): a value ≥ 0.5 says that this
  principal component is random diffusion and not a conformational transition.
  It is computed per replica.

`--bootstrap N` changes the number of resamples (10000 by default).

### The ligand, referred to the site and not only to the protein

If a distant loop moves, the global fit drags the ligand along and its RMSD
rises without it having moved out of the pocket. `analyze` detects the site
(residues within `--site-radius` of the ligand **in the reference**), realigns
on it and reports `sitio` (how much the pocket deformed) and `ligando_sitio`.
Comparing the two ligand RMSDs tells you whether the motion belongs to the
ligand or to the protein.

The site is computed **once, on one frame**, and kept in `analysis/site.dat`:
cpptraj's distance-based mask is not used inside the `rms` command because
cpptraj re-evaluates it on every frame, and then the set of atoms being fitted
would change along the trajectory. With `--site-residues '12-20,45'` you pass it
by hand.

And it **warns** when the result does not support what you wanted to show: if
the ligand exceeds 5 Å of RMSD (possible dissociation), if the reactive distance
is below the threshold less than 10 % of the time (non-productive geometry →
check the starting pose), if the 95 % CI of an observable **includes zero**, if
it varies by more than 30 % between replicas, if fewer than 10 independent
samples are left, if a PC is diffusion, or if the ligand RMSD differs by more
than 1 Å between the global frame and the site frame.

---

## 7.5 Queues, disk and other engines

### Chunked production and SLURM

```bash
molechestra md-inputs -o systems/X --chunk-ns 10 --slurm --slurm-chain 4
sbatch submit.slurm
```

Production is split into `rep*/md.001.nc`, `md.002.nc`, … chained through their
restart files. **Each chunk is skipped if it is already done**, so the job
survives the queue's time limit: you relaunch it and it carries on where it was.
The `.rst` is renamed only once pmemd finishes cleanly, so a chunk cut in half
is redone in full instead of leaving a silent hole in the trajectory.
`--slurm-chain N` queues N dependent jobs, and the `sbatch` goes **at the
beginning** of the script: if the walltime kills it, one placed at the end would
never run.

`--chunk-ns` switches off the orchestrator's automatic cleaning. If it kept
deleting `rep*/` at startup, every link of the chain would start from scratch.

### Trajectories ten times smaller

```bash
molechestra md-inputs -o systems/X --ntwprt auto
```

Only the solute is saved in the production trajectory (tleap puts it first, and
`auto` deduces it from the prmtop): **7483 atoms out of 60,903 in 3ZDN**, 8795
out of 87,337 in 5G6R. The restart files stay complete, so resuming works just
the same. `analyze` detects the truncation on its own — by reading the atom
count from the `.nc` header —, uses the matching topology and skips the
stripping step, which is the most expensive one. What you lose is the waters: to
analyse them, `--ntwprt off`.

### Exporting to OpenMM or GROMACS

```bash
molechestra export -o systems/X --format openmm
molechestra export -o systems/X --format gromacs
```

This reproduces the **protocol**, not the run, with the parameters `md-inputs`
actually used (from `state.json`). OpenMM reads `prmtop`/`inpcrd` without
conversion, so a `run_md.py` is written with the complete protocol, including
the NVT heating ramp and the barostat switched on only afterwards. GROMACS is
converted with ParmEd and you get `topol.top`, `conf.gro`, the `.mdp` files and
the restraints with **indices local to each `moleculetype`** and their
`#include` lines already inserted.

Each folder carries a `README.md` that distinguishes what is equivalent from what
is approximate. The three that matter: `pcoupl = C-rescale` instead of the Monte
Carlo barostat (an approximation), `DispCorr = EnerPres` (essential, or the
density does not match) and `tau-t` as the **inverse** of `gamma_ln`.

---

## 7.6 Publishing: methods, environment and deposit

```bash
molechestra env      -o systems/X          # what it was run with
molechestra methods  -o systems/X          # the methods section
molechestra bundle   -o systems/X --zip    # the Zenodo deposit
```

**`env`** records the version **and the path** of every binary, the Python
modules, the hardware and the GPU, exports the conda environment in two forms
(readable and exact, with URLs) and writes an Apptainer recipe. The path
matters: on a typical workstation it shows that `pmemd.cuda` and `tleap` come
from a hand-installed `~/amber26` and not from the conda environment, something
a `conda list` would not tell you. It also computes a **sha256 digest of the
molechestra code**, which plays the role of a commit in a repository without git.
Since F237 it also records the **libc version**, because the docking search is
not portable between machines (§4.5 of the MANUAL).

**`methods`** writes the methods section by reading what the pipeline recorded
while it ran, not its defaults. It only states what is on record: whatever is
missing comes out as `[TO BE COMPLETED: ...]` and is listed at the end. It cites
only the references of what was actually used. `--lang es` for Spanish.

**`bundle`** builds the deposit: inputs, topology, every `.in` file (including
the per-replica ones with their seed), state, analyses and the environment
fingerprint, with `CHECKSUMS.sha256`, a `CONTENTS.md` explaining each file and
a `zenodo.json` ready for the form. Trajectories are left out by default — in
3ZDN, 51.1 GB against 59.7 MB for everything else — and are added with
`--include-trajectories`.

---

## 7.7 Binding modes, redocking, GaMD and predicted structures

### Which pose do I start from?

```bash
molechestra modes -o systems/X
```

It groups the docking poses by RMSD (symmetry-aware, without superposing) and
says how many **distinct** binding modes there are, which pose to seed each one
with, and writes a `run_modes.sh` with one system per mode. Measured on
3ZDN: 16 poses → **12 modes** (RR) and 15 → **10** (SS), and in both cases the
best-scoring mode is **not** the one with the best reactive geometry, with a
score difference that lies within Vina's error.

This matters because if the three replicas start from the same pose, the spread
you measure is the thermostat's and not the binding mode's.

### Does the docking reproduce a known pose?

```bash
molechestra redock -o systems/X --redock-resname LIG
```

RMSD against the co-crystallised ligand; below 2 Å counts as a hit. This is
**self-docking**, i.e. a weak test: getting it right proves nothing about a new
ligand, but getting it wrong does prove you should not trust it with one. The
case where the protocol finds the correct pose but does not rank it first is
reported separately.

### GaMD

```bash
molechestra md-inputs -o systems/X --gamd
```

Writes `gamd.in` alongside `md.in`, with the three stages in the mandatory
order. **The trajectory is not in the Boltzmann ensemble**: any population
measured on it is biased. `molechestra analyze --gamd` reweights it (second-order
cumulants, Miao 2014): it skips the cMD and the equilibration, gives the %NAC
and the reweighted PMFs (reactive distance, PC1–PC2) and the ΔV diagnosis.

### Cross-docking

```bash
molechestra crossdock -o systems/X --cross-structure A.cif B.cif ...
```

Docks the co-crystallised ligand of OTHER structures of the same protein into
the system's receptor, with the same protocol, and measures the RMSD against
the crystallographic pose. This is the strong validation; `redock` is
self-docking. With trypsin (3PTB against 7 complexes): 7/7 in pose 1.

### Predicted structures

In an AlphaFold PDB the B-factor column is the **pLDDT**, not a B-factor.
`separate` detects this on its own, reports the distribution by confidence band
and names the worst residues. `--trim-plddt 50` trims **the tails only**: a
low-confidence stretch in the middle would split the protein, and that decision
is the same one a crystallographic gap poses.

---

## 8. Acceptance suite

It reproduces 4 reference systems (P53110, PRO3 dimer, LYS9, DFR1) within
tolerance: atom count, expected DBC/NPH residues, net charge 0, NaCl pairs,
affinities within ±1–2 kcal/mol, salt concentration 149.9–151.6 mM.

```bash
pip install pytest
pytest tests/                        # unit tests (pure logic, they always run)
pytest -s tests/test_acceptance.py   # the full pipeline (skipped if env/inputs are missing)
```

`test_acceptance.py` **skips with a clear reason** if the conda env is not
active, if binaries are missing, or if the reference structures are not in
`tests/data/<SYSTEM>/` along with the real NADPH parameters. Put the inputs in
place and run again to validate the reference numbers.

It runs in two modes, through `MOLECHESTRA_ACCEPTANCE_POSE`, because Vina's docking
does not give the same pose on different machines (MANUAL §4.5):

- **`pinned`** (default): fixes the pose with `--use-pose` and compares against
  numbers measured on two machines. This is the mode that does not depend on the
  hardware.
- **`auto`**: the automatic `placepose` criterion and the numbers of the
  original protocol. It exercises pose selection, but its numbers hold per
  machine.

---

## 9. Project layout

```
molechestra/
  cli.py              # argparse: stages + 'all' + subcommands; argument inheritance
  gui.py              # 'molechestra gui': tkinter window generated from the parser
  shell.py            # run() with tee-streaming + logging + source amber.sh
  preflight.py        # per-stage checks (env/binaries/AMBERHOME/files)
  toolchain.py        # the single tool INVENTORY: automatic vs manual
  install.py          # 'molechestra install' and 'molechestra doctor'
  state.py            # the state.json manifest (resume / skip-existing / inheritance)
  config.py  paths.py  context.py  errors.py
  pdbio.py  prmtop.py  mol2io.py   # minimal readers/writers
  s01_separate.py ... s11_mdinputs.py   # one stage per module
  # preparation
  pockets.py          # fpocket: candidate pockets (proteins without a cofactor)
  loops.py            # chain gaps with PDBFixer + OpenMM refinement
  geometry.py         # D-amino acids, cis bonds, overlaps (loops and validate)
  predicted.py        # predicted structures: pLDDT
  ccd.py              # bond orders from the mmCIF _chem_comp_bond block
  modres.py  modres_param.py       # modified amino acids in the chain
  covalent.py  bonds.py            # covalent cofactors, disulfides and metal bonds
  metalsites.py       # bonded metal sites: packages taken from outside and derived here
  metal_mcpb.py  mcpb.py  mcpb_worker.py   # MCPB.py with Psi4
  resp.py  resp_worker.py          # RESP HF/6-31G(d) charges (Psi4 + resp)
  paramcache.py       # the parameter and geometry library
  cofactor_aliases.py # the same cofactor under all its names (RCSB CCD)
  reactions.py        # --reaction: reactive atoms and the NAC criterion
  dockparams.py       # docking presets + convergence measurement
  dockengines.py      # --dock-engine: Vina on the CPU or Vina-GPU 2.1
  gpuscreen.py        # --gpu-screen: one Vina-GPU invocation per batch of ligands
  batch.py  pool.py   # several substrates; N proteins x M substrates
  modes.py  redock.py  crossdock.py   # binding modes and docking validation
  # dynamics and analysis
  run_md.py  continue_md.py  gamd.py  export.py
  restart.py          # Amber restarts: reading them and checking the topology
  s12_analyze.py  analysis/        # 'analyze' (topology, cpptraj, calculations,
                      #   masks, solvent, imaging, clustering, fingerprint,
                      #   energy, summary, report, gamd_rw)
  convergence.py  mmgbsa.py  report.py
  # publishing
  envinfo.py  methods.py  bundle.py
  templates/          # mini/heat/eq/md .in + run_replicas.sh (parameterisable)
  cofactors/          # nadph.{prep,frcmod,map,json}, ligands/ and cofactors/ (the local
                      #   library), published/ (taken from outside, derived here
                      #   and mixed: provenance in its README)
environment.yml       # the single conda env (docking + fpocket + ambertools-dac=26)
tests/                # test_*.py (unit tests, one per area) + test_acceptance.py
```

## 10. Exit codes

`0` OK · `2` PreflightError (missing env/binary/file) · `3` StageError (an
external tool failed) · `4` ValidationError (charge/NATOM/counts/salt) ·
`130` interrupted · `1` unexpected error (traceback in the log).
