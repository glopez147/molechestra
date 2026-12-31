# mdprep — project master document

> Molechestra was developed under the working name mdprep; this document keeps the name in use at the
> time.

> English translation (2026-12-23) of the Spanish master document, which is kept frozen as
> `PROJECT_ES.md` (new material is written in English here). **The section numbers are the
> same in both versions**, so every `PROJECT.md §x.y` reference in the code, the tests and
> the other documents keeps resolving. Short dates such as 13/11 are day/month, all in 2026.
> Program output from the time the code was in Spanish is quoted verbatim, in Spanish. The
> identifiers the document cites were renamed when the code was translated: F906 re-pointed
> the ones whose current name was verified in `mdprep/`, and F890 of `ANALISIS.md` lists the
> ones still left, which are concentrated in §5.25 and §5.26.

> **Commit hashes** cited here refer to the private development history, up to the commit this
> public repository was exported from (each public commit names its source in its message,
> `tools/publish/sync_public.sh` writes it, F926); it is archived
> privately and available from the author on request, and those commits do not exist in this
> repository. The originating specification (`Protocolo_pipeline_MD_generalizable.docx`) and the
> Spanish originals (`*_ES.md`) named below stay in that private repository too.

A single document with **all** the project's information: what it is, how it is
built, which decisions are closed and why, what is verified and what is not,
and where the known risks are. Meant as a basis for audits ("where can this
fail?") and for planning improvements.

- Practical use and examples → `README.md`
- Source specification → `Protocolo_pipeline_MD_generalizable.docx` and `PROMPT_mdprep.md`
- Cofactor parameters → `mdprep/cofactors/README.md`

**Last updated:** 2026-11-11 · **Version:** 0.1.0 · **Status:** the
pipeline runs **end to end against the real tools** on the GPU station and
the lab server (holo, apo, metals, modified residues, covalent cofactors; `.cif` →
validated `prmtop` → MD on GPU); the suite passes on the PC, the GPU station and the lab server.
Publishable production defaults: Langevin + Monte Carlo barostat, stepwise
equilibration, GAFF2 with RESP HF/6-31G(d) charges (§5.7, §5.19). All the
findings in `ANALISIS.md` (F1–F116) are closed; the history is in §15.

---

## 1. What it is

A Python CLI that, given **a protein** (CIF/PDB), **optionally a
cofactor** and **a ligand as SMILES**, reproducibly produces:

```
structure + SMILES  ──►  solvated prmtop/inpcrd + MD inputs + replica orchestrator
```

It orchestrates external tools via `subprocess` (gemmi, pdb2pqr/PROPKA, RDKit,
Meeko, AutoDock Vina, Open Babel, fpocket, AmberTools 26) and only implements in
Python what does not already exist: column-based PDB parsing, AMBER renaming,
Kabsch superposition, salt accounting, the parameter library, cavity
selection and reading the mmCIF's chemical dictionary.

**The cofactor is parameterised on its own too.** If you do not pass it
`.prep`/`.lib` (and there is no published set), the `param` stage assigns it
GAFF2 types with antechamber, RESP HF/6-31G(d) charges with Psi4 + `resp`,
completes it with parmchk2 and stores the result in the library; next time it
reuses it without recomputing. The
bond orders come from the mmCIF's own `_chem_comp_bond`, not from a
perception by geometry (§5.6).

**Scientific origin:** the *Saccharomyces IRED* project (yeast imine
reductases + NADPH + dihydro-β-carboline iminium). The protocol's defaults
are validated there; the software generalises them without changing them.

**Target environment:** native Ubuntu (or WSL2/Ubuntu), a single conda env
`mdprep` (+ `mdprep-qm` with Psi4). The development machine is Windows: it runs
the unit tests, but not the full pipeline.

---

## 2. Design principles (project invariants)

| # | Principle | Practical consequence |
|---|-----------|-----------------------|
| 1 | **The state between stages is files on disk** | any stage is re-run or inspected on its own; there is no server and no database (the `gui` only assembles the command) |
| 2 | **One stage = one subcommand = one module** | `s01_separate.py` … `s11_mdinputs.py`, stable names |
| 3 | **Fail early and with instructions** | a preflight per stage before touching anything; typed errors with an exit code |
| 4 | **Nothing silent** | every subprocess is checked; the DEBUG log keeps the exact command and its output |
| 5 | **Reproducible** | fixed seeds (ETKDG 42, Vina 42), persisted `.sh` scripts, hashes in `state.json` |
| 6 | **The console always wins** | order of precedence: flags > arguments already recorded in `state.json` (when re-entering) > `--config` > library (`--cofactor`) > defaults |
| 7 | **Do not invent science** | if real parameters are missing, it aborts; numbers are never fabricated (see §11.3) |
| 8 | **One single source of truth per thing** | tools → `toolchain.py`; paths → `paths.py`; stages → `__init__.STAGES`; scientific defaults → `defaults.py` (F370); water/ion/reserved names → `resnames.py` (F367) |

---

## 3. Module map

```
mdprep/
├── cli.py            argparse; stage dispatch + all/run + utilities
├── __init__.py        __version__ and STAGES (canonical order of the 11 stages)
├── __main__.py         python -m mdprep
│
│   ── infrastructure ──
├── shell.py          run() with tee-streaming, run_script() (.sh + amber.sh), logging
├── preflight.py      per-stage checks: env, binaries, modules, AMBERHOME, files
├── errors.py          MdprepError / PreflightError(2) / StageError(3) / ValidationError(4)
├── context.py         Ctx (args, paths, state, work) + is_apo()/has_cofactor()
│                           + no_ligand()/ligand_copies() (--no-ligand, §6.5)
├── paths.py          canonical names of every file in the work dir
├── resnames.py       residue names of water, salt and reserved ones (F363-F367):
│                           WATER, SALT_IONS, BULK_SOLVENT, RESERVED
├── state.py           state.json: completed stages + hashes + arguments + meta
├── config.py          --config YAML/TOML (fills in only what did not come from the console)
├── defaults.py        register of the scientific defaults (value + source): the
│                           last rung of the precedence (F370)
├── pdbio.py          fixed-width PDB (columns; altLoc and iCode included)
├── ccd.py            chemical dictionary of the mmCIF: bond orders of the cofactor
├── modres.py         modified amino acids: catalogue, detection and policies
├── modres_param.py   parameterise a non-standard residue (caps + ff14SB
│                           backbone) and the LEVELS of precision of the library
├── resp.py           level 'resp': constraints of the fit and respgen/resp
├── resp_worker.py    the HF/6-31G(d) ESP with Psi4. Runs in ANOTHER interpreter
│                           (environment 'mdprep-qm'): it imports nothing from mdprep
├── reactions.py      catalogue of reactions -> reactive atoms and NAC criterion
├── covalent.py       covalently bound cofactor: detection and tautomer
│
│   ── toolchain ──
├── toolchain.py      INVENTORY: AUTO (conda) / QM (Psi4) / MANUAL (licence)
├── install.py        'mdprep install' and 'mdprep doctor'
│
│   ── cross-cutting capabilities ──
├── pockets.py        fpocket: cavities, centre, box, table, interactive selection
├── paramcache.py     parameter library: cached ligands + registered cofactors
│
│   ── stages ──
├── s01_separate.py   CIF→PDB, loops, metals, modres, protein/cofactor split, box centre
├── s02_protonate.py  pdb2pqr+PROPKA, AMBER renaming, disulfides
├── pdb2pqr_worker.py the N-terminal end of an incomplete PRO (F170). Runs in the
│                     pdb2pqr interpreter; it is not imported from mdprep
├── s03_ligprep.py    SMILES→3D (ETKDGv3+MMFF)→PDBQT, unique atom names
├── s04_recprep.py     cofactor(H) + protein(H) → rigid PDBQT receptor
├── s05_dock.py       Vina; multi-box + N independent runs with convergence
├── s06_param.py      GAFF2 types + RESP (or ABCG2) charges + parmchk2 + saveoff; library
├── s07_placepose.py  choose pose (productive distance | affinity) + Kabsch
├── s08_assemble.py   protein + cofactor(map) + ligand → complex.pdb
├── s09_tleap.py      ff14SB/TIP3P/gaff2, 2 passes (neutralise+solvate, 150 mM
│                          salt), table of water models, --hmr, FF mixing warning
├── s10_validate.py   charge 0, NATOM, counts, salt, impossible and strained bonds, geometry
├── s11_mdinputs.py   mini1/2/3, heat, eq1..N, md .in + run_replicas.sh (mini1 on CPU; mini1-3 and per-box restart with --membrane)
├── s12_analyze.py   'analyze' subcommand: the orchestrator only (analyze())
├── analysis/            the pieces of 'analyze', in layers (each one uses only
│                         those above it): constants, topology, config,
│                         cpptraj, calculations, energy, summary, report
├── sitecheck.py     'site-check' subcommand (F461): was the ligand still in
│                         the site at the end of the equilibration? 'analyze'
│                         runs it too, and the mark goes to site_check.json
├── prmtop.py        single reader of the prmtop (one pass, fixed width)
├── restart.py       reader of Amber restarts (ASCII rst7 and NetCDF) and
│                         check that the .rst is FROM that topology
├── mol2io.py        minimal mol2 reading/writing
├── run_md.py          'run' subcommand (launches the orchestrator)
├── continue_md.py     'continue' subcommand (writes the next stretch of
│                         production from a prmtop + a .rst)
├── convergence.py    convergence and uncertainty of the MD observables
├── mmgbsa.py         MM/GBSA with MMPBSA.py: input and reading of the output
├── report.py         HTML report of the analysis, with the figures inside
├── gamd.py           GaMD preset for 'md-inputs --gamd'
│
│   ── structure, bonds and metals ──
├── bonds.py          bonds between residues that tleap does not deduce (disulfides,
│                          metal–ligand, peptide bonds of MCPB): enlaces.json
├── loops.py          chain gaps with PDBFixer + OpenMM refinement (CPU) and D/cis control
│                          and of the length of the junction's peptide bond (F881)
├── geometry.py       D amino acids, cis, Ile/Thr stereochemistry, methyls, overlaps,
│                          peptide bond length and strain of a bond (F881)
├── water.py          geometry of the explicit H₂O that mdprep builds (TIP3P;
│                          MCPB and the docking receptor, F188)
├── predicted.py      predicted structures (AlphaFold/ESMFold/Boltz): pLDDT
├── metalsites.py     bonded metal sites: packages taken from outside and derived here (§5.20)
├── metal_mcpb.py     --metal-sites mcpb: MCPB.py inside 'param' (§5.25)
├── mcpb.py           bridge MCPB.py ↔ Psi4 and 'mdprep mcpb' (§5.25)
├── mcpb_worker.py    the QM of MCPB with Psi4 (env 'mdprep-qm', like resp_worker)
│
│   ── subcommands outside the stages ──
├── batch.py          several substrates from a .smi
├── pool.py           N proteins × M substrates from 'batch' (§5.24)
├── modes.py          how many different binding modes the docking left
├── redock.py         does the docking reproduce the crystal pose?
├── crossdock.py      does it get it right with ligands from other structures? (§5.23)
├── export.py         the prepared system to OpenMM or GROMACS
├── envinfo.py        'env': exactly what it was run with
├── methods.py       'methods': the methods section from state.json
├── bundle.py         'bundle': the deposit for Zenodo
├── gui.py            'gui': tkinter window built FROM the parser (§5.26)
│
│   ── parameterised science (data + decisions, not flow) ──
├── dockparams.py     publishable docking presets + convergence across runs
├── cofactor_aliases.py table of CCD species: aliases, charges, reactive atoms,
│                           resname renaming in .lib/.mol2/.prep
│
├── templates/            mini.in.tmpl, heat.in.tmpl, eq.in.tmpl, md.in.tmpl, run_replicas.sh.tmpl
└── cofactors/            parameter library (see §8)
    └── published/        parameters taken from outside (cofactor sets of Ryde,
                          Walker, Gready, Sühnel, Stuchebrukhov; three of metal/),
                          derived here (residues/; four of metal/, §5.20) and
                          mixed (ligands/: Malloci 2015 charges, GAFF2 types and
                          frcmod regenerated here) + index.json + README.md with
                          provenance
tests/                    test_*.py, one per area (test_units, test_geometry,
                          test_metalsites, test_mcpb, test_resp, test_pool,
                          test_campaign...) + test_acceptance.py (4 reference
                          systems, skipped without env/inputs)
```

Total (2026-10-09): ~29,700 lines in 71 modules of `mdprep/` (including
`analysis/`) and ~13,900 in 32 test files. The green test count is in §12.

---

## 4. Data flow (what produces what)

```
--structure ─► s01 separate ─► protein_raw.pdb ─► s02 protonate ─┬─► protein_amber_H.pdb ─┐
                    │                                            └─► protein_amber.pdb ───┼─► s08
                    ├─► cof_<chain>.pdb ──────────────► s04 recprep ◄───────────────┘     │
                    ├─► cof_chains.json                      │                            │
                    └─► center.json (+ pockets.json)         ▼                            │
                              │                        receptor.pdbqt                     │
--smiles ─► s03 ligprep ─┬─► lig.pdbqt ──────────────────────┼──► s05 dock ─► dock_out.pdbqt
                         └─► lig_ref.pdb ─► s06 param ─┬─► LIG.mol2 ─┐        dock_energies.json
                                                        ├─► LIG.frcmod│        dock_candidates.json
                                                        └─► LIG.lib   │                    │
                                                                      ▼                    ▼
                                                            s07 placepose ─► LIG_pose.pdb ─┤
                                                                            pose_table.json│
                                                                                           ▼
                                                                              s08 assemble ─► complex.pdb
                                                                                           ▼
                                          s09 tleap ─► SYS.prmtop + SYS.inpcrd + solv.pdb
                                                                                           ▼
                                          s10 validate ─► validation.json
                                                                                           ▼
                                          s11 md-inputs ─► *.in + run_replicas.sh ─► run
```

### File contracts (own formats)

| File | Contents | Written by | Read by |
|---------|-----------|------------|--------|
| `center.json` | `{center, box, source, center_on, apo, candidates[]}` | s01 | s05, s07 (fallback) |
| `pockets.json` | list of cavities: `{rank, center, box, score, druggability, volume, n_alpha, extent, files}` | s01/`pockets` | user |
| `pockets_input.pdb` | the `.cif` of `pockets --structure` converted to PDB (F350: it used to be written over `full.pdb` and overwrote the loops modelled by s01) | `pockets` | `pockets` |
| `cof_chains.json` | `[{chain, file, atoms}]` (empty = apo mode) | s01 | s04, s07, s08, s09, s10 |
| `dock_energies.json` | `{affinities[], center, box, exhaustiveness, n_poses, seed, chosen_rank, source}` | s05 | s07 |
| `dock_candidates.json` | comparison of cavities + `chosen_rank` | s05 | user |
| `pose_table.json` | `{select_by, cof_reactive_xyz, chosen_pose, rows[]}` | s07 | user |
| `validation.json` | charge, NATOM, counts, salt requested/obtained | s10 | user / tests |
| `state.json` | `{version, stages{...}, meta{...}}` with hashes of inputs/outputs. It is written atomically (`state.json.tmp` + `os.replace`); if it cannot be read, it is copied to `state.json.corrupt.<fecha>` and it aborts instead of starting clean (F347) | all | `--skip-existing`, s06 (charge, SMILES) |
| library `meta.json` | ligand: `{key, ident, ident_kind, resname, charge, ff, smiles, atom_names, n_atoms, stored_at}` · cofactor: `{name, files, lib_resname, charge, reactive, note, placeholder}` | s06 / `params --add` | s06, `--cofactor` |

---

## 5. The 11 stages in detail

| Stage | Tool | Minimum input | Output | Typical failure points |
|-------|------|---------------|--------|--------------------------|
| **s01 separate** | gemmi (+fpocket, PDBFixer) | `--structure` | `entrada.<ext>` (a copy of the input structure, F224), `protein_raw.pdb`, `cof_*.pdb`, `cof_chains.json`, `center.json`; with `--on-gaps model`, `loops_model.pdb` + `loops_model.json` (the system's loop, which is reused: F555) | non-existent cofactor resname; explicit `--center-atom` missing; `--center-on ligand` with several copies and without `--ligand-ref-copy` (F145); fpocket with no cavities; metal with no model; gap longer than `--max-gap`. It removes only (and warns about) the **end**-of-chain amino acids without N/CA/C, which make pdb2pqr abort (F143), and the OXT that sits further than `MAX_BOND` (2.5 Å, `validate`'s cut-off) from the C of its residue, which is not a carboxylate but a deposition error: it names it in the log and in `state.json` (`removed_detached_oxt`) and pdb2pqr puts the OXT back from the template (1HZY SER A365, F217) |
| **s02 protonate** | pdb2pqr30/PROPKA | `protein_raw.pdb` | `protein_amber_H.pdb` (with H), `protein_amber.pdb` (heavy atoms), `protein.pqr` | non-standard residues; chain gaps; pdb2pqr rejects the structure; **interior** residue with an incomplete backbone (it aborts saying which one and what to do, F143); chain that starts at a PRO with the CD missing (a pdb2pqr defect: it picks the 3 H terminus and blows up in `rebuild_tetrahedral`; it is worked around by running pdb2pqr through `pdb2pqr_worker.py`, which leaves the NPRO unit with 2 H and charge +1 —the same branch pdb2pqr takes with a complete PRO, and the one tleap builds—, and if it still fails it aborts naming the PRO and the ways out, F170); another internal pdb2pqr traceback when applying the pKa values (it aborts with the way out: `--log-level DEBUG` or `--titration none` + `--res-state`) |
| **s03 ligprep** | RDKit + Meeko | `--smiles` (with `--no-ligand`, s03/s04/s05/s07 are skipped: §6.5) | `lig.sdf`, `lig.pdbqt`, `lig_ref.pdb` | invalid SMILES; ETKDG does not embed; Meeko changes its API between versions |
| **s04 recprep** | Open Babel | protein(H) + `cof_*.pdb` | `recN.pdb`, `receptor.pdbqt` | obabel leaves the charges at 0 (Vina/Vinardo do not use them; that is why there is no `--sf ad4`, F102) |
| **s05 dock** | Vina (python API) | `receptor.pdbqt`, `lig.pdbqt`, `center.json` | `dock_out.pdbqt`, `dock_energies.json`, `dock_candidates.json` | box outside the maps; box too small for the ligand; RAM of the maps |
| **s06 param** | antechamber, Psi4 + resp, parmchk2, tleap | `lig_ref.pdb` + charge | `LIG.mol2/.frcmod/.lib` **and** `<COF>.mol2/.frcmod/.lib` (+ entries in the library) | SCF/sqm does not converge (at the RESP level it is retried without AM1, F146); wrong charge/multiplicity; missing GAFF parameters; cofactor with a metal |
| **s07 placepose** | RDKit + NumPy | `dock_out.pdbqt`, `LIG.mol2` | `LIG_pose.pdb`, `pose_table.json` | meeko does not rebuild poses; no substructure match; `--lig-reactive` wrong |
| **s08 assemble** | (Python) | protein heavy atoms + pose (+ cofactor + map) | `complex.pdb` | incomplete cofactor map; atom names that do not match |
| **s09 tleap** | tleap | `complex.pdb`, `.lib`, `.frcmod` (+ cofactor) | `SYS.prmtop/.inpcrd`, `solv.pdb` | missing parameters; PLACEHOLDER (aborted on purpose); chain gaps |
| **s10 validate** | parmed, cpptraj | `prmtop` + `inpcrd` | `validation.json` | charge ≠ 0; different NATOM; copy counts; bonds > 2.5 Å; strained bonds ≥ 10 kcal/mol with the r0 and the k of the prmtop itself, E = k (r−r0)² (escape hatch `--allow-strained`; bonds with H only WARN, as do those that go BETWEEN residues and are not the peptide one —disulfide, metal–ligand, declared adduct: each has its own limit—, and so do the peptide ones more than 5 σ from Engh & Huber, F881); D amino acids or overlapping atoms (with periodic images, box or octahedron; two heavy atoms of the box solvent at 0.7-1.5 Å across a face only warn, F540); declared bonds that are missing; salt out of range (warning) |
| **s11 md-inputs** | (Python) | *(nothing; with `--keep-waters`, `complex.pdb` + prmtop/inpcrd)* | `mini1/2/3.in`, `heat.in`, `eq1..eqN.in`, `md.in`, `run_replicas.sh` (+ `crystal_waters.json`) | crystallographic waters that cannot be located in the prmtop by coordinates (F383); mask longer than 255 characters |
| **run** | pmemd.cuda / sander | `*.prmtop` + `*.inpcrd` | trajectories | engine missing (licensed Amber); GMAX during heating |

### 5.6 Parameterising the cofactor

`param` also gets the cofactor ready, in this order:

1. **The console wins.** With `--cofactor-prep/-lib` (or `--cofactor NAME` already
   resolved against the library) nothing is touched.
2. **Do we have it already?** It is looked up in the library by the key
   `<resname>-q<charge>-<ff>-n<atoms>`. If it is there, its `.lib`/`.frcmod` are
   copied to the work dir and **antechamber is not run**.
3. **If it is not there, it is parameterised** and saved for later runs.

The delicate part is step 3: a crystallographic cofactor arrives **with no
hydrogens and no bond orders**. Letting a tool guess them from the geometry
gives a different molecule — with the NADPH of 5G6R, Open Babel returns the
**oxidised** form (C4N sp2 with 1 H instead of sp3 with 2). So:

```
_chem_comp_bond from the mmCIF  ─┐
crystal coordinates             ─┼─►  .mol2 with orders + PDB names
H and charges by valence        ─┘         │
                                           ▼
             antechamber -fi mol2 -j 5 -dr no  (GAFF2 types; respects the orders)
                                           ▼
                   Psi4 (ESP HF/6-31G(d)) + resp  ──►  RESP charges (§5.19)
                                           ▼
                         parmchk2  ──►  tleap saveoff  ──►  library
```

The H atoms and the formal charges come from standard valence rules at
physiological pH (terminal phosphate/sulfate/carboxylate O deprotonated,
hydroxyl with H); the total is compared against `--cofactor-charge` and, if they
do not match, a warning is issued. For NADPH it gives −4, as it should.

> **Quality:** these are computed parameters (GAFF2 + RESP), not published ones.
> If there is a set from the literature for the species (e.g. Ryde's NADPH),
> that one is preferred. The level is written into the entry's `meta.json`.

**Scientific defaults** (see §5.7): pH 7.4 · box 20×20×20 Å (it grows if the
ligand does not fit) · exhaustiveness 32 · 20 poses · seed 42 · **GAFF2 + RESP
HF/6-31G(d)** (ABCG2 with `--am1bcc`) ·
ff14SB + TIP3P + Joung-Cheatham ions · truncated octahedron, 10 Å buffer · salt
150 mM (N = round(salt_mM × waters / 55500) ≈ waters/370) · **Langevin
thermostat (ntt=3, gamma_ln=2.0) · Monte Carlo barostat (barostat=2)** ·
100 ps heating · **500 ps equilibration in 5 stages (5→2→1→0.5→0
kcal/mol)** · 50 ns production, 3 replicas, dt 2 fs (4 fs with `--hmr`).

### 5.7 Publishable production defaults

All four can be reversed from the console, and the combination `--thermostat
berendsen --barostat berendsen --eq-stages 1 --ff-ligand gaff --charge-model
bcc --am1bcc` reproduces the `.in` files and the parameters of the original
protocol **exactly** (verified).

| What | Default | Original protocol | Why |
|-----|---------|--------------------|-----|
| Thermostat | `ntt=3, gamma_ln=2.0` (Langevin) | `ntt=1` (Berendsen) | Berendsen **does not sample the canonical ensemble**: it suppresses the kinetic-energy fluctuations and produces the *flying ice cube*. The published recommendation is to discontinue it except to replicate earlier work |
| Barostat | `barostat=2, mcbarint=100` (Monte Carlo) | `ntp=1` + `taup` (Berendsen) | Same problem, and MC is more efficient |
| Equilibration | 5 stages of 100 ps, `5→2→1→0.5→0` | one 500 ps stage at 1 kcal/mol | going from 1 to 0 in one go gives the solute a shove just as production starts; the last stage (`ntr=0`) lets volume and density settle **outside** the data that get measured |
| Ligand and cofactor | **GAFF2 + RESP HF/6-31G(d)** (§5.19); ABCG2 as a fallback | GAFF + AM1-BCC | GAFF2 has been the recommended one for years; RESP is the charge model ff14SB was derived with, and ABCG2 —the BCC refitted for GAFF2— lowers the error on hydration free energies: MUE from **1.22 to 0.57 kcal/mol** against AM1-BCC (He et al. 2025, Table 2, n = 642, GAFF2 + TIP3P, doi 10.1021/acs.jctc.5c00038). Measured by us against FreeSolv (§12.20) the three levels **cannot be told apart detectably with n = 38**: that improvement falls inside the paired CI, which does not refute it |

**Consequence of Langevin:** `ig` stops being decorative. It goes into heat, into
each equilibration stage and into production, different for each replica; the
orchestrator substitutes it in all of them. The `.in` files in the root
directory carry `ig=IG_PLACEHOLDER` and **are not runnable by hand**: the entry
point is `run_replicas.sh` (the title of each file says so).

**Consequence of GAFF2 — it is not cosmetic.** The solvated system changes size:
5G6R holo goes from 87,337 to 91,290 atoms (+4.5 %). Isolated on the GPU station: with
the **same `.lib` files** and the **same `complex.pdb`** (identical byte for
byte), changing only `leaprc.gaff`→`leaprc.gaff2` takes the waters from 26,269
to 27,592. The cause is `addions`, which places the neutralising ions on a grid
that depends on the solute's vdW radii: with GAFF2 the 19 Na⁺ land somewhere
else and the enclosing box grows. That is why the acceptance suite **pins** the
force field each number was measured with (§12.4).

### 5.8 Other preparation and control options

- **`--hmr`** (`tleap` stage): *hydrogen mass repartitioning* with
  `cpptraj hmassrepartition` (it skips the solvent by design). It leaves the
  solute's H at 3.024 amu while conserving the total mass, saves the original as
  `<SYS>.prmtop.pre-hmr`, and `md-inputs` sets `dt=0.004` only by reading it from
  `state.json`. `validate` checks that the topology really is repartitioned.
  **Measured on the GPU station: 121.96 → 200.63 ns/day (1.64×)** on 5G6R holo.
- **`--water`**: `WATER_MODELS` (tip3p, spce, tip4pew,
  opc, opc3) drags along the solvation box and the ion `frcmod` that goes with
  it, and a model outside the table **aborts** instead of silently falling back
  to TIP3P. `ff19SB` with water other than OPC warns. With OPC/OPC3 the salt
  is always Li/Merz (F108): with no metals, the 12-6 of `frcmod.ionslm_126_opc[3]`
  (Sengupta et al. 2021); with metals, the `--ion-model` set, which covers metals
  and salt with a single scheme (with `1264`, the salt also carries C4). With no
  metals, `--ion-model` has no effect, just as with TIP3P.
- **`--center-on residues`** + `--center-residues 'A:187,A:120-122'`: centres the
  box on the heavy-atom centroid of the catalytic residues. It is the way out
  for the already documented case in which fpocket's ranking does not find the
  site. It aborts if any of the requested residues does not exist.
- **Physical checks**: `assemble` aborts if the ligand or the cofactor end up
  overlapping the rest of the system (heavy atoms at <2.0 Å; `--allow-clashes`
  to carry on), and `validate` computes the minimum separation between the
  solute and its periodic image.
- **Provenance of the published parameters**: every package in
  `cofactors/published/` declares its `ff_origin` and `tleap` warns when
  families are mixed (e.g. Ryde's NADPH in ff94 with the protein in ff14SB),
  leaving it in `state.json` for the methods section. A package with
  `"retirado"` in the `index.json` (today `fadh-stuchebrukhov`, F119) is not
  listed and asking for it aborts; the files stay in the repository so that it
  can be checked.
- **`--heat-ps` / `--eq-ps` / `--eq-stages` / `--dt` / `--temp` /
  `--gamma-ln`**: duration and conditions of heat, eq and production.
- **`--keep-waters {none,site,all}`** (+ `--water-radius`): keeps the
  crystallographic waters. Only the oxygen, resname `WAT`, and tleap rebuilds the
  H. Verified on 5G6R: NATOM 91,290 → 91,293 and the mass goes up by exactly
  18.016. **Since F383 (2026-11-24) the O of each one is restrained together with
  the solute** (same weight) in mini1-3, heat and eq1-eq4; in the last stage
  (weight 0) it is free like everything else. `validate` (and `md-inputs` if it
  is missing or the prmtop changed) locates them in the prmtop **by coordinates**
  (`xtal_waters.locate`: Kabsch of the heavy atoms of `complex.pdb` onto the
  inpcrd, because `solvateoct` rotates and translates the solute; every O has to
  fall within ≤ 0.02 Å of a single `WAT` O, otherwise it aborts) and leaves the
  residue numbers (1-based) in `crystal_waters.json`. The mask is built only by
  `s11_mdinputs.restraint_mask`: `'!:WAT,Na+,Cl-|(:306&@O)'` (no blanks: cpptraj
  splits the line at the spaces). 255-character limit (sander 26:
  `character(len=256)` in `src/include/md.h` plus the `;` that findmask adds;
  pmemd 26 accepts 1024): if it is exceeded, it aborts. Oracle on 1CA2 (1 water,
  residue 306): cpptraj, sander, pmemd and pmemd.cuda select 4034 = 4033 of the
  solute + 1; the OpenMM export restrains the same atoms. The GROMACS export
  cannot (F384) and says so.
- **`--dock-waters {none,metal,all}`** (F157, 2026-11-18): which waters from
  `--keep-waters` enter `recprep`'s rigid receptor. Default `none` (project
  decision: the ligand can displace them and `assemble` removes the one left at
  < 2.2 Å, F58).
  `metal` = those with the O in the first shell of a non-bonded ion from
  `ions_xtal.pdb`, with the criterion of F114 (the **per-metal** M–O cut-off of
  `metalsites.cutoff_de_ion`, Harding 2006 + MESPEUS 2024: F189 and F190; metals
  from `MCPB_METALS`) **minus the alkali metals** (`_iones_de_sitio`, F192,
  project decision, 2026-11-18): mdprep does not take a crystal Li⁺/Na⁺/K⁺ as a
  site because it **may** come from the buffer, from the crystallisation salt or
  from the cryoprotectant, and then its water would block the docking site
  without being part of any site.
  It is a **project judgement, not a cited datum** (there are alkali sites that
  are chemistry: the allosteric Na⁺ of a class A GPCR, thrombin's, the
  monovalent-activated enzymes), and that is why it fails towards the
  **permissive** side —the docking sees a larger cavity, which is the `none`
  default for all the waters— and the detour is one flag away:
  `--dock-waters all`. The list is not new: it is
  `s02_protonate.ALKALI`, the same one `protonate` already uses to decide not
  to force the state of a donor coordinating them. `_warn_about_alkalis` **logs
  which waters** were left out and because of which ion (WARNING only if one
  really was lost; otherwise INFO). Neither the ion nor the water leaves the
  system: both go to the MD anyway when the complex is assembled. **What the
  alkali metal does still count for** is `_metals_of_each_water`
  (F188, the H atoms): a Na⁺ stuck to the water of a Zn can make that water show
  up as a **bridge** and, with two alkali metals, put it on the «3 or more ions»
  path, which can abort. Along the real path only Na and K arrive (they are the
  two alkali metals in `SUPPORTED_IONS`; Li is not there and only comes in
  through `--metal-sites mcpb`, which is a bonded site and does not go through
  `--dock-waters`). `all` = all of them. A water comes in with 2 H (the O ends up
  `OA` with two `HD`: donor/acceptor for Vina, which does not look at the H
  position **when scoring**; `obabel -xr` does use it to type the receptor, F188)
  and a hydroxide with 1 (`OA` + 1 `HD`, measured with real Open Babel in F191):
  **how many** is decided by `--metal-water`, further down.
  **The H atoms are built by mdprep, not by `obabel -h`** (F188: obabel is not
  deterministic). `agua.hidrogenos` builds the TIP3P H₂O (r = 0.9572 Å,
  H–O–H = 104.52°; Jorgensen et al. 1983), the same function MCPB's QM model
  uses. If the water is in the first shell of a `--keep-ions` ion (the criterion
  of `_aguas_de_iones`, untouched; here the alkali metals **do** count, because a
  Na⁺ is still a cation: F192 filters which waters are chosen, not how their H
  atoms are built),
  the H atoms go **away from the ion**, and `_h_del_lado_del_metal` controls it
  with a guard that has no thresholds: every H has to end up further from the ion
  than the O (`d(H,M) > d(O,M)`; if that fails, the M–O–H angle is certainly
  < 90°, i.e. the cation against the proton). That fixes the M–O–H angle, not the
  rotation about the O–M axis: the azimuth is still a convention. What holds
  without a source is that the H atoms point **away** from the cation; that the
  ion falls exactly on the bisector (C2v, M–O–H = 127.74°) is an idealisation of
  this repository.
  **Bridging water** (`_metals_of_each_water` returns 2 or more ions: dinuclear
  site, F188 review): the bisector goes against **−Σuᵢ** (O→M unit vectors) and
  the H–O–H plane ends up **perpendicular to the M–O–M plane**. **With 2 ions**
  that gives M–O–H = acos(−cos(52.26°)·cos(M–O–M/2)) ≥ 90° against **each** of
  them, whatever the M–O–M; **with 3 or more there is no guarantee** (an uncommon
  but real configuration: there are clusters with O atoms bridging more than two
  metals), and that is why the guard is evaluated against all of them and
  **aborts** with a message of its own saying that the abort is expected and what
  to do. The bridging-water WARNING also comes in two versions, one per case
  (F188, 2nd review: before it was a single one and with 3 ions it promised a
  false guarantee two lines before the abort). That the H–O–H plane ends up
  perpendicular to the M–O–M one is this repository's **sp3/lone-pair
  idealisation** (VSEPR), better founded than the C2v of the single-ion case
  because the M–O–M is set by the crystal, but it **is not a measured datum**:
  X-rays do not see those hydrogens. If that bridge comes in as a µ-hydroxide
  (**F191**, the normal case with `--metal-water auto` in a Zn site), the single
  H goes on that same bisector `b` but **inside** the M–O–M plane, which leaves
  the O trigonal planar (see the limit noted in `--metal-water`).
  If it coordinates none, `agua.EJE_SIN_METAL` is used, an
  **arbitrary convention** (H–O–H bisector on +x) that only guarantees
  reproducibility and comes out with a WARNING. With that, two identical runs
  give the same `receptor.pdbqt` byte for byte (in another work dir only the
  `REMARK  Name = <path>` line that obabel copies from the input file changes).
  **Reproducible is not stable:** with 0 or 1 ion the azimuth is fixed by
  `agua._perpendicular_a` (ref = x or y depending on `|u_x| < 0.9`), which looks
  at the input's coordinate frame, so the result **is not invariant under
  rotations** (up to 1.514 Å of RMSD over {H1,H2}, the maximum possible; a
  perturbation of 1e-7 Å that crosses the threshold flips the plane): re-refining
  or re-aligning the structure changes the H atoms. With 2 ions the frame comes
  from the ions and it is equivariant. `recprep` also aborts
  if the H atoms do not pass the three **distance** checks of
  `_geometria_de_las_aguas`: every H at bonding distance from its O (band
  `D_OH_MIN`/`D_OH_MAX` = the cut-offs of `geometria.CORTE_SOLAPE` and
  `s10_validate.MAX_ENLACE`), every O with the H atoms that belong to it (2 for
  the water, 1 for the hydroxide), and the 2 H of a water not overlapping
  (`D_HH_MIN` = the same `CORTE_SOLAPE`, in its literal sense: two atoms that are
  **not** bonded); since F188 it is a postcondition of the construction, and what
  it really catches is two overlapping crystal waters. The H–O–H angle is not
  checked (that would need a new tolerance with a source: a linear water passes).
  Since `obabel -xr` types by geometry over the whole receptor, with waters in
  the receptor `recprep` also types the **same receptor without them**
  (`receptor_sin_aguas.pdbqt`, `_tipos_que_cambian_las_aguas`) and warns with a
  WARNING —it does not abort— if any of them changed the AutoDock type of a
  protein/cofactor atom (C → A is inert for Vina, F102; N → NA is not, F188). The
  comparison is by key (chain, resseq, icode, resname, name): the atoms whose key
  disappears —obabel re-perceived the residue and renamed it— are left out, and
  since the 2nd review of F188 they are **counted and reported** instead of
  falling silently.
  Without `--keep-waters` it aborts before running anything.
  It is in the `STAGE_ARGS` of
  `recprep` and `dock`; `methods` says whether they went in. The water of a
  bonded site (ZAFF, MCPB) always comes in with the site
  (`_metals_for_docking`).
- **`--metal-water {auto,h2o,oh}`** (F191, 2026-11-18): which **species** a
  **first-shell** water from `--dock-waters` enters the docking receptor as. It
  is the same question `--zn-water` answers for the bonded ZAFF site, and it is
  settled the same way: mdprep **does not guess**. Default `auto`, which decides
  **only where there is a source** and everywhere else leaves the usual H₂O
  **with a WARNING** that gives the ways out
  (`--metal-water h2o|oh` or `--dock-waters none`).
  - **Why it warns and does not abort** (scientific review): aborting is the
    convention when a parameter that **changes a number** is missing; here it
    changes none. **Measured** with AutoDock Vina 1.1.2 on the PC
    (`tools/validation/f157_vina_water_h.py`, acetone at 2.8 Å, n = 1):
    `un_h` = **−0.23245** kcal/mol, identical to `con_h` (`sin_h` = +0.27276). It
    is what the XS typing predicts (`donor_NorO = bonded_to_HD(a)` is a boolean:
    `OA` + 1 `HD` and `OA` + 2 `HD` both fall into `XS_TYPE_O_DA`) and Vina does
    not score the H atoms. What this entry corrects is **which species is
    declared**, not the affinity.
  - **It decides:** the water that **bridges exactly 2 ions** of
    `MU_HYDROXIDE_METALS` (`ZN`) comes in as a **µ-hydroxide**, 1 H on the outer
    bisector `b` of `_marco_puente` (no new number: r(O–H) is still TIP3P's, and
    M–O–H = 180° − (M–O–M)/2 ≥ 90°, i.e. the F188 guard passes by construction).
    The water that **coordinates no ion** comes in as H₂O.
  - **Source:** kinetic pKa **5.7–6.2** of the Zn(II)/Zn(II) bridge of
    phosphotriesterase, assigned by the authors to the bridging hydroxide
    (Aubert, Li & Raushel, *Biochemistry* 43 (2004), 5707–5715,
    doi 10.1021/bi0497805, full text read).
  - **Threshold:** no new one. It is Henderson–Hasselbalch (OH⁻ the majority
    species ⟺ pH > pKa) with `PKA_MU_HYDROXIDE = 6.8`, the **highest** quoted pKa
    (a dizinc biomimetic analogue, He & Lippard 2000, quoted verbatim by Aubert
    2004). With `--ph` ≤ 6.8 the criterion does not apply and the user decides
    again. The WARNING prints the Henderson–Hasselbalch percentage at the run's
    pH (80 % at 7.4; 56 % at 6.9) and the uncertainty budget, because the margin
    is only 0.6 units.
  - **It does not decide** (it warns and leaves H₂O): the **terminal** water of
    an ion, because the pKa is fixed by the site and not by the metal —~7 in
    carbonic anhydrase II (Avvaru 2010) and **9.2** in alcohol dehydrogenase
    (Evans & Shore 1980; Andersson 1981), both tetracoordinate Zn(II), on either
    side of pH 7.4—; the bridge of **Ni or Mn** (a structural assignment yes
    —urease, Benini *et al.*, *Structure* 7 (1999), 205–216; arginase, Cama *et
    al.*, *Biochemistry* 43 (2004), 8987–8999— but **with no pKa**, and
    transferring the Zn one is exactly what the source measures to move by up to
    +1.8 units when the metal changes in the same site, against a margin of 0.6);
    the one that includes **Cd** (measured and ambiguous: 6.4–8.0), **Fe** (the
    source is Fe(III) —purple acid phosphatase, Klabunde *et al.*, *J Mol Biol*
    259 (1996), 737–748— and the crystal does not give the oxidation state; with
    Fe(II) the bridge is less acidic, that is, the extrapolation would go to the
    unsafe side), Cu, Co, Mg, Ca or the alkali metals; and the bridge between
    **3 or more** metals (the quoted pKa is for a µ2 and a µ3 O is quite a bit
    more acidic).
  - **Geometry: a declared idealisation (decided on 2026-11-19, F191).** The H on
    `b` inside the M–O–M plane leaves the three angles at the O adding up to
    360°, i.e. the O **trigonal planar**, not pyramidal (a real µ-hydroxide is
    pyramidal and its H comes out of the plane). It stays that way, but stated as
    what it is: *how far* it comes out of the plane is not a constant of the
    metal pair and in the best documented case it is caused by the hydrogen bond
    that H accepts (doi 10.1039/b515889c),
    of that H in a dinuclear site there is **no direct observation in the PDB**
    (census: 262 neutron structures, none; the CSD was not consulted; the 7
    bridging oxygens that do have their D seen are alcohols, 54–72° out of the
    plane, but their fourth substituent is a C that fixes the side), and choosing
    one of the water's 2 H atoms would introduce a **sign** that the input does
    not determine and that mirrors if the order of the ions changes. The planar
    bisector is the average of those two mirror solutions. All measured in
    `test_f191_the_mu_hydroxide_h_lies_in_the_plane_as_a_declared_idealisation`
    and in `tools/validation/f191_neutron_census_mu_oh.py`.
  - **It does not reach the MD:** `assemble` puts each kept water back as `WAT`
    with the O alone and tleap rebuilds 2 H for it, so the species only counts
    for the docking receptor. The parallel with `--zn-water` is not symmetric in
    that.
  - **What it is NOT:** X-rays do not see those H atoms. The only direct
    observation (neutrons of carbonic anhydrase II, Fisher *et al.*, *Acta Cryst*
    D66 (2010), 1178–1183) sees the Zn solvent as **D₂O** at a crystallisation
    pH > 9, where the pKa predicted hydroxide; the authors attribute it to H/D
    exchange and to the environment, so it does not refute the pKa ≈ 7 but it
    does leave the matter open. That is why the µ-hydroxide comes out with a
    WARNING that says so.
  It is in the `STAGE_ARGS` of `recprep` and `dock` (it changes the receptor), in
  the GUI with the rule «needs `--dock-waters metal` or `all`», and `methods`
  says how many waters came in as µ-hydroxide.
- **`--on-gaps model`** (+ `--max-gap`, default 10): rebuilds the short
  **internal** gaps with PDBFixer, on `full.pdb` and before the split (the new
  residues have to go through `protonate`). The terminal stretches and the long
  gaps are deliberately not modelled (an internal gap longer than `--max-gap`
  stops `separate`). Each model is refined with OpenMM on CPU and is discarded
  if it brings D amino acids, cis peptide bonds or clashes (F66). PDBFixer is an
  **optional** dependency of the inventory; without it, the error says how to
  install it and what the alternative is. **One loop per system (F555/F556):**
  the chosen model is left in `loops_model.pdb` with its provenance in
  `loops_model.json` and in `state.json` (`modeled_loops.provenance`: sha256 of
  the previous `full.pdb`, `--max-gap`, attempts, seed, PDBFixer/OpenMM
  versions); every later `separate` run in that work dir **reuses** it. If the
  input or `--max-gap` changed, it is remodelled with a WARNING that says what
  changed; other versions of PDBFixer/OpenMM or a different number of threads do
  NOT trigger remodelling, but the reuse WARNING names them (F559); on reuse the
  long-gap brake is run again with the current run's `--chains` (`open_gaps` in
  the provenance, F557);
  `--remodel-loops`
  forces a new model; a hand-edited `loops_model.pdb` aborts. PDBFixer
  and the H placement of `Modeller.addHydrogens` in the refinement get a
  fixed seed (`loops_seed` = 42 from the registry, attempt i → 42 + i) and
  OpenMM's CPU platform runs with 1 thread (with more, its minimisations do not
  repeat bit for bit even with the same input): that way it is repeatable on one
  machine, but not across machines or OpenMM versions (measured in F556), and
  that is why the model is saved instead of being redone.
- **Full NAC criterion in `analyze`** (`--nac-triplet` + `--nac-angle`):
  the definition of a *near attack conformation* asks for distance **and** angle;
  with the distance alone a frame in which the atoms are close but badly oriented
  counts as productive. The report gives `% NAC` and how much the distance alone
  was overestimating. With `--nac-face` the attacked **prochiral face** is also
  classified (the sign of a dihedral) and the ratio between populations is given,
  which is the stereoselectivity prediction. mdprep does not assign pro-R/pro-S:
  that depends on CIP and on the atom order the user passes.
- **SMILES checks in `ligprep`** (they warn, they never correct): groups that at
  physiological pH are usually ionised (SMARTS; it does not flag amides, anilines
  or sulfonamides) and unspecified stereocentres, saying which one ETKDG chose. A
  specified stereocentre that the 3D does not respect is a `StageError`.
- **`--keep-ions`** (+ `--ion-model {126,1264,hfe,iod}`): closes the practical
  part of **F5**. It keeps the monoatomic ions (`ZN` `MG` `MN` `FE`
  `FE2` `CU` `CU1` `NI` `CO` `CA` `CD` `HG` `K` `NA`, charges verified against
  `atomic_ions.lib`) with the **Li/Merz non-bonded** model: the 12-6 default in
  normal use since 2026-10-17 (F105: until then the 12-6-4 default was built
  without its C4 term); `1264` adds the C4 with ParmEd's `add12_6_4`. The
  bonded models are in §5.20 (packages taken from outside and derived here)
  and §5.25 (MCPB.py).
  Verified against carbonic anhydrase II (3KS3):
  `Errors = 0`, charge +2.000000, 30,704 atoms.
  **First shell (F114, citation closed in F189):** even if the ion goes in
  non-bonded, `protonate` looks at who coordinates it in the crystal with the
  **per-metal** cut-off of `metalsites.generic_cutoff`. The M–O cut-off comes
  from Harding (2006), *Acta Cryst.* **D62**, 678–682, Table 3 (p. 681), row
  «Maximum M—O distance accepted (Å)»: Ca 2.8 · Mg 2.5 · Mn 2.5 · Fe 2.5 ·
  Co 2.5 · Cu 2.5 · Zn 2.5 · Na 2.8 · K 3.2 (in the paper that row is the
  bidentate-carboxylate threshold; here it is extrapolated to water, backbone
  carbonyl and the OH of Ser/Thr/Tyr, which the paper does not bound). For N
  (2.5 Å) and S (2.8 Å) Harding publishes no cut-off and in mdprep they do
  **not** depend on the metal: the usual ones are kept, bounded with his Table 4
  (p. 682) plus the 0.4 Å of the outlier criterion in Methods (p. 679) —the
  2.8 Å of the S exceed that sum by 0.05 Å—, and for Ca, Mg, Na and K Table 4
  gives no M–N or M–S at all.
  **The metals Harding does not cover (F190, 2026-11-18)** come from Table S1
  of the supplementary material of **MESPEUS** (Lin, Su, Huang & Hsin, 2024,
  *Nucleic Acids Res.* **52**(D1), D483–D493, doi 10.1093/nar/gkad1009), which
  gives target distances for 40 metals with the number of observations and
  **reproduces Harding's Table 4** on the nine they share. The cut-off is the
  largest measured M–O (water or carboxylate) + those same 0.4 Å, to one
  decimal —a criterion that returns 8 of the 9 values of Harding's Table 3 (it
  fails on Mn: 2.6 against 2.5), so those nine are **left untouched**—:
  **Li 2.4 · Ni 2.5 · Cd 2.8 · Sr 3.0 · Ba 3.2**; for Ni and Cd the same table
  measures the N(His) and the S(Cys) and their N and S cut-offs come from there
  (Ni 2.5/2.7; Cd 2.7/2.9, wider than the global one). A metal that **neither**
  of the two covers (**Hg** from `--keep-ions`; Ag, Al, Au, Cr, Mo, Pb, Pd, Pt,
  V from `MCPB_METALS`) **aborts** if it has any donor **of those that stage
  looks at** within ≤ 3.2 Å (the widest published cut-off), saying what datum
  was looked for and why it is not enough (`metalsites.NO_PUBLISHED_CUTOFF`); if
  it has none, a warning is issued and it carries on.
  Of the five new ones, `--keep-ions` and `--dock-waters metal` only reach Ni
  and Cd (the only ones in `SUPPORTED_IONS`); Li, Sr and Ba, only `--metal-sites
  mcpb`. A cut-off larger than the `cut_off` that mdprep writes for MCPB.py
  (2.8 Å: K and Ba 3.2 · Sr 3.0 · Cd–S 2.9) leaves a donor that enters the
  first shell and the protonation but that **MCPB.py does not bond**: `separate`
  warns about it (scientific review of F190). What falls between the cut-off and
  MCPB.py's `cut_off` (2.8 Å) does not come in but **is reported**, in
  `protonate` and in `separate`'s generic site
  (scientific review: that is where the long Jahn–Teller axials of Cu(II) fall).
  The same holds for `--dock-waters metal` (§5.8, which since **F192** does not
  even look at the alkali metals) and for MCPB's generic site (§5.25).

### 5.9 Convergence, uncertainty and binding site (2026-09-19)

Two additions to `analyze`, both of them **pure post-processing** of the `.dat`
files cpptraj already writes (the trajectory is not touched again):

**Convergence and uncertainty (`mdprep/convergence.py`).** It is always
computed, with no flags. Three things that answer different questions:

1. *Block averaging* within each replica: the frames of an MD run are
   correlated, so `n` frames are not `n` data points. It gives the statistical
   inefficiency `g` and the effective number of samples `n/g`. The plateau of
   the curve is estimated with the **maximum**, which overestimates the error a
   little — the right direction in which to be wrong. The full curve is left in
   `data/block_averaging.dat` for plotting.
2. *Bootstrap between replicas*, with a **fixed seed** (a CI that changes
   between runs cannot be published). It is reported alongside the Student
   interval because with few replicas the percentile bootstrap cannot go outside
   the observed range and underestimates; the t is the honest reading. With n=3,
   t=4.303 is used, not 1.96.
3. *Cosine content* of the PCs (Hess 2000): a random diffusion produces
   principal components that are literally cosines. Above 0.5 the "collective
   mode" is an artefact of the sampling. It is computed **per replica**, because
   the concatenation of several is not a time series.

`analyze` warns only when the 95 % CI includes zero, when the CV between
replicas exceeds 30 %, when fewer than 10 independent samples are left and when
a PC is diffusion. `--bootstrap N` changes the resamples (default 10000).

**Per observable and declared method (checklist of Grossfield et al.,
LiveCoMS 1:5067, 2019).** `convergencia.por_observable` brings together in one
entry the mean between replicas with its 95 % CI (t) and its n, and the `g`,
`n/g` and frames of each replica (`convergence.por_observable`, which crosses
`entre_replicas` with `dentro_de_replica` by the name of the series). It adds no
threshold and no verdict; an observable without a time series of its own
(% below threshold, mean RMSF) is left without `g` instead of inheriting one.
Since F139 (2026-11-13) each replica carries `plateau`: True, False or None (no
points with which to judge it). The criterion is a choice of our own
(`PLATEAU_SALTOS` = 2): the last sem against the one two doublings earlier,
within their errors added in quadrature; the bar sem/√(2(m−1)) is from
Flyvbjerg and Petersen 1989, the rule is not (they judge the plot by eye). The
per-observable entry carries `sin_plateau` (False or None); there `g`, `n/g`
and the correlation time are bounds, and the table and `methods` say so. The
measured error rates are in F139 and in the MANUAL. `convergencia.metodo`
(`METODO_INCERTIDUMBRE`) describes each computation with its citation, and the
summary records `start_frame`/`stop_frame` (what was discarded from the
production).

**Ligand RMSD referred to the site (`--site-radius`, `--site-residues`).** The
ligand's `rms ... nofit` after aligning the whole protein mixes two things: how
much the ligand moved in the pocket and how much everything else moved. That is
why the site is detected (residues with some atom less than 5 Å from the ligand
**in the reference**), the fit is redone on it and the measurement is taken
again. `sitio` (how much the pocket deformed) and `ligando_sitio` are reported.

Two details that make this correct and not decorative:

- the site is computed **once, on one frame**, and is left as a list of numbers
  in `analysis/site.dat`. cpptraj's distance mask is not used inside the `rms`,
  because cpptraj **re-evaluates it at every frame**: the set of atoms the fit
  is done on would change along the trajectory and the RMSD would mean nothing;
- the block goes **at the end** of the script, because an `rms` with fitting
  reorients the frame and all the `nofit` ones above have to have been computed
  already.

With fewer than 4 residues the fit is degenerate: it is skipped with a warning
that says what to do (a larger `--site-radius`, or `--site-residues` by hand).

---

### 5.10 MM/GBSA and HTML report (2026-09-19)

**MM/GBSA (`--analyses mmgbsa`, `mdprep/mmgbsa.py`).** It is left **outside
`all`** on purpose, for two reasons: it runs `sander` on every frame (12 min
for 3×100 frames in 3ZDN) and it is the easiest method in the field to quote
wrongly. It is asked for by name, and it can be combined:
`--analyses all,mmgbsa`.

Single trajectory, one run **per replica** — averaging the three would hide the
only honest error there is — and the receptor includes the cofactor because the
cofactor is part of the site, not of the analyte.

Three things that separate a usable number from an invented one, and all three
cost one failed attempt each against the real tools:

1. **The Born radii have to match the `igb`.** tleap leaves `mbondi` (the igb=1
   one); using it with igb=2 or 5 computes the solvation with a different model
   and **nothing fails**. `IGB_RADII` picks them on its own
   (1→mbondi, 2/5→mbondi2, 7→bondi, 8→mbondi3).
2. **`strip.prmtop` keeps the box.** `parmstrip` removes the solvent but not the
   box information (IFBOX=2, the truncated octahedron), and `mmpbsa_py_energy`
   aborts with *«gb>0 is incompatible with periodic boundary conditions»*. It is
   fixed with `cpptraj parmbox nobox` before anything else.
3. **The complex is not made by `ante-MMPBSA.py`.** That one only writes the
   complex if you give it a **solvated** prmtop with `-s`; with an already dry
   one it generates receptor and ligand and nothing more. The complex is built
   with `parmed changeRadii` on the `strip.prmtop` without a box, and the other
   two come from it, inheriting both corrections. (Besides, neither parmed nor
   ante-MMPBSA overwrite: you have to delete the remains of a previous run or
   they abort with *FileExists*.)

**The error MMPBSA.py prints is underestimated** and `analyze` says so: its
`Std. Err. of Mean` divides by `sqrt(n_frames)` assuming independent frames.
That is why the per-frame CSV is asked for (`-eo`) and the error is recomputed
with the block averaging of §5.9.

**The cache knows its parameters.** The results are reused, so
`mmgbsa/params.json` stores which `igb`, `saltcon`, `interval` and mask they
were computed with; if they change, it is recomputed, and the report always
describes what was **actually** run and not what the current flag asks for.
Reusing an igb=2 computation and reporting it as igb=8 would be a false methods
section, which is worse than not having the number.

**Each cache also knows its source (F294, 2026-11-23).** `params.json` was not
enough: if the production was re-simulated in the same folder, `analyze` reused
`rep*_strip.nc` and the MM/GBSA of the old trajectory (the P6 case on the lab server: the
10 ns RESUMEN came out identical to the 2 ns one, rc=0). Now every `analyze`
cache (`strip.prmtop`, `ref_strip.rst`, `rep*_strip.nc`, `site.dat`, the MM/GBSA
topologies and each `FINAL_RESULTS_MMPBSA.dat`) has next to it a
`<archivo>.source.json` (`mdprep/analysis/fingerprint.py`) with the path
(relative to the work dir), size and `mtime_ns` of each input, plus the options
that change the result (solvent mask, stride/start/stop, MM/GBSA parameters). If
it does not match, it is redone with a `LOG.warning` that says what changed; the
cascade comes out on its own because the fingerprint of a replica's MM/GBSA
includes that of `rep{i}_strip.nc`. A cache without a fingerprint (earlier
versions) is recomputed with a warning: it cannot be verified, and reusing it is
exactly the silent failure of F294.

The method's five caveats go **next to the number** in the report, not in a
footnote.

**HTML report (`analysis/informe.html`, `mdprep/report.py`).** A single
self-contained file: the figures go embedded as `data:` URIs, so it opens with a
double click, is sent by e-mail and is archived as an attachment. The **content
comes from the `RESUMEN.md`** already built and converted to HTML: duplicating
the tables in two formats would be a guarantee that at some point they say
different things. Six figures: RMSD (global against the site's, superimposed),
reactive distance + histogram, **the distance-vs-angle diagram of the NAC
criterion**, RMSF with the site marked, PC1–PC2 landscape and the block
averaging curve.

matplotlib is optional: without it the report is written anyway, with tables and
a note of what is missing. `--no-html` skips it. An error while drawing never
brings down an analysis that is already computed.

---

### 5.11 Queues, chunks, trajectory size and other engines (2026-09-19)

**Production in chunks (`--chunk-ns`).** The production is split into chunks
chained by their restarts: `rep*/md.001.nc`, `md.002.nc`, … Each chunk **is
skipped if it is already done**, so the orchestrator can be relaunched after an
interruption — a queue limit, a node going down — and carries on where it was.

Two details that make this really work:

- The `.rst` is written to `.tmp` and is **renamed only once pmemd has finished
  properly**. Its existence *is* the mark of "chunk complete": a chunk cut in
  half is never taken as done, because if it were the trajectory would be left
  with a silent hole.
- `--chunk-ns` **forces `CLEAN=0`** in the orchestrator. `CLEAN` deletes `rep*/`
  at start-up, that is to say it would delete the chunks already done; in a
  SLURM chain that means never finishing.
- With `CLEAN=0` **every stage whose `.rst` is already done** is skipped: the
  minimisation, the heating and each chunk of the equilibration, with the same
  `.tmp` → `mv` guard (F473). Before, only the minimisation was skipped, so each
  relaunch burned 100 ps of `heat` + 500 ps of `eq` per replica whose result was
  thrown away, and left on disk `eq*.out` files that were not those of the
  equilibration the kept chunks came from.
- But "the `.rst` exists" is not enough (F490): `heat`/`eq*` are skipped only if
  their `<etapa>.prov` (sha256 of prmtop, inpcrd, effective `.in`, input
  coordinates and DISANG if the `.in` reads it) matches the current inputs
  exactly; if not, that stage and the following ones are redone. By content and
  not by mtime (the lab server's NTFS, `cp -a`, `tar -m`). If there are production chunks
  made on top of an equilibration that no longer corresponds, it aborts with
  exit 13 before running anything (provenances are not mixed).
  `ADOPT_PROVENANCE=1` adopts a MISSING record (directories from the F473
  version), never a different one, nor a stage later than another just redone,
  nor one whose effective input (`rep*/<etapa>.in`) states an `ig` other than
  the one the script gives it (F486). The minimisation has its own `mini3.prov`
  (prmtop, inpcrd, `mini*.in`), which replaces the old mtime guard
  `mini3.rst -ot $PRMTOP`.

The chunks all come out equal (the total is divided among `ceil(prod/chunk)`) so
that there is **a single `md.in`** and not a special one for the tail.

**Continuing an MD run (`mdprep continue`, 2026-11-28, F471).** The MD is run in
parts: 100 ns, they are analysed, 100 ns more. A new subcommand **outside `all`**
(module `continue_md.py`, like `run_md.py`) which **only writes** the next chunk
(`md.in` + `continue.sh` + `CONTINUE.json` in `continue_NNN/`) and runs nothing,
the same division of labour as `md-inputs` ↔ `run`. Two modes:

- **extend a run of your own** (`continue -o work --add-ns N`): topology, last
  `.rst` of each `rep*/` and production settings come from the work directory.
  The chunk length is taken from the `md.in` that is already there, or from the
  last `continue` chunk if there was one (F475), and **is not recomputed** from
  `--prod-ns`: that is precisely F470. The new chunks carry on the numbering in
  the same `rep*/`, so `analyze` reads the two batches as a single trajectory
  with no flags;
- **from files from anywhere** (`--prmtop X --rst a.rst [b.rst …] -o seg`): one
  `--rst` per replica; the topology and the restarts are copied inside `-o` and
  the chunk is left self-contained and portable (the paths in `continue.sh` are
  relative to the folder that contains it, and the script uses the COPY of the
  prmtop: F480). A bilayer (Lipid21 residues in the prmtop, the same list as the
  rest of mdprep) without `--membrane` aborts, because the `md.in` is built from
  the template and would be left with `ntp=1` (F482). To analyse the old batch
  and the chunk together with `--traj`, `analyze` concatenates the folders with
  the same name in the order given and checks it against the chunk's
  `CONTINUE.json` (F481). `-o` has to be free: with no `rep*/md.rst` and no
  `rep*/md.NNN.rst`, no previous segments, no prmtop of the same name and other
  content and no `rep*/start.rst` different from the `--rst` (F487: it numbers
  from 001 and the script skips the chunks that have a `.rst`, so in a folder
  that had already run it ran nothing and recorded the ns all the same).

**The verification is the core of the feature**, because a `.rst` that is not
from that topology does not make pmemd complain: it runs and returns numbers.
`mdprep/restart.py` reads the restart (ASCII `rst7` and classic NetCDF, its own
parser, no new dependencies) and aborts on: a write cut in half (counting
numbers in ASCII; comparing the size against the maximum `begin + size` of the
header in NetCDF), absence of
velocities or velocities all at zero (a minimisation restart looks almost the
same and `irest=1` needs them), a different NATOM, a box present/absent against
IFBOX, and — the one that matters — **another system with the same NATOM**: the
median of `|r − req|/req` over the bonds of `BONDS_INC_HYDROGEN` has to be
≤ 0.05. With `ntc=2` SHAKE holds them at their `BOND_EQUIL_VALUE` (relative
tolerance 1e-5) and even without SHAKE the thermal deviation is ~2.7 % for
`k = 340 kcal/mol Å²` at 300 K; another system gives deviations of the order of
the bond itself. The `dt` is **measured** from the masses of the prmtop handed
over (HMR), it is not remembered from a flag.
Declared limits (F477, measured in a test): it does not see a residue or ligand
displaced as a whole, nor two enantiomers of the same ligand with the same atom
order, nor other parameters on the same connectivity; for the last one, in the
own-run mode the sha256 of the prmtop is compared with the one the previous
chunk recorded (F476).

**How many ns there were before is measured (F474).** Counting numbers only
catches a cut write: pmemd rewrites the WHOLE restart every `ntwr` steps, so a
run that died between two writes leaves a complete restart of an intermediate
step. Each production piece (`md.rst`, `md.NNN.rst`) is measured with its
`.out`: `tiempo del restart − «begin time read from input coords»`, and it is
finished only if the `.out` has the final averages at `NSTEP = nstlim` and
`Final Performance Info`, and the restart's time matches the end of the `.out`
within the resolution at which the two of them print it. In the own-run mode a
piece that did not finish aborts; without an `.out`, `ns_before` is left at
`null`. It is recorded per replica
(`ns_before_by_replica`/`ns_total_by_replica`); the single `ns_before` only if
they all agree, and `methods` says «not measured» or gives the range (F488/F489,
before it recorded the minimum and wrote the batches without the first one). In
the by-files mode the sibling `.out` is read if it exists, a warning is given
and it is recorded in `source_run`.

**Seeds.** Amber's restart does not carry the state of the random number
generator, so a chunk with the same `ig` would repeat the same sequence of
Langevin forces (Sindhikara et al. 2009, doi 10.1021/ct800573m, which names
sequential restarts in its abstract). Since F485 the seed is PER CHUNK, not per
segment (before, the chunks of a segment shared a single `md.in`):
`ig(réplica r, tramo k) = s_r + k`, with `k` the global number of the chunk and
`s_r` the replica's seed in that batch (in `md-inputs`, the heat/eq one; in a
segment, `base + 100000 × segmento`, or the value of `--seeds` without
shifting), raised by 1 if it collides with one already used.
The rule lives in `mdprep/seeds.py` and holds just the same for
`run_replicas.sh` with `--chunk-ns` and for `continue.sh`; the table is written
into the script (relaunching gives the same `ig`) and is recorded as
`chunk_seeds` in `state.json → stages.md-inputs.extra`, in `CONTINUE.json`, in
`state.json → meta.continuations` (a list, it is not overwritten) and in the
text of `methods`, which declares that the production was done in batches and
with which seeds. `--seeds` still overrides the `s_r`.

Since F486 the heating and each equilibration stage also have an `ig` of their
own (they are the same chain of restarts: `heat` from `mini3.rst`, each `eqN`
from the restart of the previous one): `heat` keeps `s_r` and stage `n` uses
`s_r + EQUIL_OFFSET + n`, with `EQUIL_OFFSET = SEED_STRIDE // 2 = 50000`, an
index (not a physical parameter) that leaves the stages far from the chunks of
the first batch (`s_r + k`) and from the `continue` segments (one `SEED_STRIDE`
higher, or the value of `--seeds`), raised by 1 if it collides. It is computed
before the production table, which avoids it, just like the GaMD `ig`;
`continue` also counts it as used. It is written into `run_replicas.sh`
(`EQ_SEEDS`) and into `state.json` (`equil_seeds`, `equil_seed_rule`,
`equil_seeds_raised`, `equil_seeds_kept`); the `rep*/<etapa>.in` is written only
when the stage runs. A stage that already ran underneath finished chunks (with
`CLEAN=0`) keeps the `ig` it ran with, read from its `rep*/<etapa>.in` (or from
the previous record, or `s_r`): there it is never redone (F490) and a new `ig`
would be a false record. Those kept values belong only to the `rep*/` of the
work folder (F585): the script also carries `EQ_SEEDS_FRESH` (the rule with
nothing kept) and `WORK_DIR`, and every system folder that is not `WORK_DIR`
(`[ . -ef "$WORK_DIR" ]`) runs with that one; `state.json` records it as
`equil_seeds_fresh` (and `chunk_seeds_fresh` for the production) only when it
differs.

**What this uncovered** (F470, F472, F473): raising `--prod-ns` with a
`--chunk-ns` that does not divide it changed the chunk length underneath the
chunks already done and the total reported was not the one simulated (now
`md-inputs` aborts and sends you to `continue`); `analyze` sorted `md.nc`
**after** `md.001.nc`, which turns the time axis around when continuing a run
without chunks; and the orchestrator redid the heating and the equilibration in
full on every relaunch with `CLEAN=0` (now every stage with its `.rst` done is
skipped, with the same `.tmp` → `mv` guard as the chunks).


**SLURM (`--slurm`).** It writes `submit.slurm` with the headers parameterised
(`--slurm-partition/-time/-gres/-cpus/-account`). With `--slurm-chain N` the
job **queues the next one as soon as it starts**, with `--dependency=afterany`
on itself: this is done at the beginning and not at the end on purpose, because
if the walltime killed it an `sbatch` placed at the end would never get to run.
Since each link skips what is already done, the last ones are no-ops of a few
seconds, and `MDPREP_CHAIN_LEFT` bounds the chain so that it does not go on
queueing forever.

**Trajectory size (`--ntwprt auto|off|N`).** `ntwprt` makes the production
trajectory carry only the first N atoms. Since tleap builds the system in the
order `loadpdb complex.pdb` → `addions` → `solvateoct` →
salt (ions in waters of the box chosen with a fixed seed, F111), **the solute is
always the initial block** and `auto` deduces it from the
prmtop itself. Measured: 3ZDN **7483 of 60903 atoms (12 %)** and 5G6R 8795 of
87337 (10 %), that is to say a trajectory ~8–10× smaller. The `.rst` files still
carry the complete system, so resuming works just the same.

`analyze` detects it on its own: it reads the number of atoms from the
trajectory's **NetCDF header** (its own parser of ~25 lines; netCDF4 is not in
the environment and it is not worth bringing it in to read one integer),
compares it against the complete prmtop and against the stripped one, and if it
matches the second it uses the stripped topology and skips the stripping step.
Without that, cpptraj aborts with «Number of atoms in NetCDF file (7483) does
not match … (60903)», which does not say that the cause was `ntwprt`. Both use
the same cut (the first residue of `s11_mdinputs.SOLVENTE_BULK`), so a crystal
ion that comes before the solvent is solute in the trajectory and in the
analysis (F120), and a `strip.prmtop` cached with a different number of atoms is
redone.

A known and declared limitation: with `--keep-waters` the crystallographic
waters are `WAT` residues and break the initial run, so they are left out of the
automatic trimming. For that case there is `--ntwprt N`.

**`analyze` with split trajectories.** `cfg.trajs` has become a list of
**pieces per replica**; those of one replica are loaded together and in order
with several `trajin`. A loose element is wrapped in `__post_init__`, so
everything from before still holds. With an explicit `--traj` the usual
criterion is kept (one file, one replica) unless the names are mdprep chunks.

**Exporting to another engine (`mdprep export --format openmm|gromacs`).** It
reproduces the **protocol**, not the run: between different engines the
trajectories diverge from the first step, and promising anything else would be a
lie. The parameters come from `state.json` (what `md-inputs` recorded), not from
the defaults.

*OpenMM* needs no conversion — it reads `prmtop`/`inpcrd` directly — so what is
written is a script with the complete protocol. Three things that took some
getting right:

1. mdprep's `heat.in` is **NVT with a 100 → T ramp** in the first 10 %. The
   script heats in the same way and **adds the barostat only afterwards**, with
   `reinitialize(preserveState=True)`.
2. With `--hmr` the masses **already come redistributed in the prmtop**: passing
   `hydrogenMass` again would leave them at ~4.5 amu. The script knows this
   through `HMR_EN_EL_PRMTOP`.
3. The trajectory comes out in DCD; the LEEME says how to convert it to `.nc`.

*GROMACS* does get converted, with ParmEd on the same files. What has to be done
right:

- The indices of `[ position_restraints ]` are **local to each
  `moleculetype`**, not global. The system is split into several molecules (in
  3ZDN there are 4 of solute: two pieces of protein because of the 32-39 gap,
  FAD and LIG), and numbering over the whole system would restrain the wrong
  atoms **without anything failing**. `Structure.split()` is used, which returns
  the molecules in the same order in which ParmEd writes them.
- The `#include` lines are inserted **automatically** into their
  `moleculetype`: the `topol.top` of a solvated system has ~83,000 lines and
  editing it by hand is exactly where it breaks.
- `DispCorr = EnerPres` is **indispensable**: AMBER always applies the analytic
  dispersion correction and GROMACS does not, and without it the density and the
  pressure do not match.
- `tau-t` is the **inverse** of `gamma_ln` (AMBER asks for a frequency in ps⁻¹,
  GROMACS for a time in ps).
- `pcoupl = C-rescale` is a declared **approximation** of the Monte Carlo
  barostat: it is not the same algorithm, but it is the only one in GROMACS that
  samples the correct NPT during the equilibration.
- **Bilayers (F491, 2026-12-06).** A membrane system was being exported with an
  isotropic barostat. Now it comes out with AMBER's semi-isotropic ensemble
  (`ntp=3, csurften=3, gamma_ten=0.0`, F483): in OpenMM
  `MonteCarloMembraneBarostat(P, 0 bar·nm, T, XYIsotropic, ZFree, MCBARINT)`
  (API doc.: «designed specifically for membrane simulations. It assumes the
  membrane lies in the XY plane»; tension «in bar*nm»); in GROMACS
  `pcoupltype = semiisotropic` with C-rescale and two values of `ref-p` and
  `compressibility` (mdp-options 2026.4: «Two values each for compressibility
  and ref-p are required, for x/y and z directions respectively»). The detection
  is `export._membrane_system`: `state.json` (`md-inputs.membrane`/`ntp`,
  `tleap.membrane`, `meta.membrane`) and, if none of that says «membrane», the
  residues of `membrane.lipid_residues()` in the prmtop (with a warning). The
  README says which AMBER protocol it is compared against (`ntp=3` run,
  md-inputs not run, or an `ntp=1` recorded on a bilayer). The algorithm is a
  declared approximation: AMBER uses Berendsen (Lipid21 measured that MC
  depresses the area per lipid by 3.78 Å²), OpenMM only has MC and C-rescale is
  Berendsen + a stochastic term. The cut-off is exported at 9 Å as in AMBER
  (Lipid21's 10 Å is not applied in `md-inputs`, pending F393) and the README
  declares it. `tau-p = 1.0` ps is not AMBER's Berendsen `taup` (0.2/5.0 ps): it
  is declared, not copied. *(The business of the cut-off and the `tau-p` has
  been superseded by F525 and F527: see the next point.)*
- **Membrane protocol in the export (F527, 2026-12-06).** F520 changed what
  `md-inputs` writes for a bilayer and the export was still on the water
  protocol. Now `export._protocol(ctx, membrane=)` reads from `state.json` the
  keys of F521/F525 (`cut`, `heat_ps`, `heat_from_K`, `heat_to_K`,
  `eq1_ramp_ps`, `taup_md`) and, if they are missing, the constants of
  `s11_mdinputs` (`MEMBRANE_CUT`, `MEMBRANE_HEAT_*`, `MEMBRANE_NPT_RAMP_PS`,
  `MEMBRANE_TAUP`); no number duplicated. Translation: a cut-off of 10 Å in
  heat/eq/md and 9 Å in the minimisations (OpenMM: `setCutoffDistance` +
  `Context.reinitialize(
  preserveState=True)` after minimising; GROMACS: `rvdw`/`rcoulomb` via the
  `.mdp`); heat NVT 0 → 100 K over the whole stage from rest and the rise to T
  in eq1 under NPT (OpenMM: a stepped ramp of 20 steps that also moves the
  temperature parameter of the MC barostat; GROMACS: `annealing = single`, with
  `gen-vel = no` because the minimised `.gro` carries no velocities and grompp
  sets them to zero); lipids held only in mini1/mini2 (`MINI_LIPIDS_FREE`,
  shared with md-inputs; OpenMM: a second force `k_lip`; GROMACS: includes
  `POSRES_LIP_<w>` with the atoms of Lipid21 residues of each moleculetype,
  split by atom like the `restraintmask`, F531); `tau-p` = `MEMBRANE_TAUP`.
  `skinnb` has no equivalent and is not
  needed: it is pmemd's pair-list buffer (OpenMM does not expose that parameter;
  GROMACS sizes it with `verlet-buffer-tolerance`). If the md-inputs record of a
  bilayer predates F520 or was made without `--membrane`, the export aborts with
  the instruction to regenerate it (F530). The cut-off of `mini.in.tmpl` comes
  from `DEFAULT_CUT` (F532).
  Detail and verification in ANALISIS F527.
- **`refcoord-scaling = all` (F513, 2026-12-06).** Measured with `gmx grompp`
  2026.3 on an exported bilayer: pressure coupling + absolute position restraints
  is a WARNING («Use the refcoord_scaling option») and
  `run_gromacs.sh` runs without `-maxwarn`, so the export to GROMACS of
  any system stopped at eq1. The NPT stages with restraints now carry
  `refcoord-scaling = all`. pmemd scales the references by the centre of mass of
  each molecule (`pbc.F90::pressure_scale_restraint_crds`, CPU branch) and
  GROMACS has no per-molecule option; `com` (a single centre of mass for
  everything) made the eq1 of a bilayer blow up in 2 out of 2 runs and `all` ran
  20 ps stably (detail in ANALISIS F513).
- `vdw-modifier = none` and `coulomb-modifier = none` (F148, 2026-11-13):
  GROMACS shifts both potentials by default so that they are zero at the
  cut-off. According to its manual (mdp-options) that «does not affect the
  forces or the sampling», but it moves the potential energy; `None` is the
  option that the manual itself points out as useful «when comparing energies
  with those computed with other software». They go in explicitly so as not to
  depend on the version's default.
  **Measured** (2026-11-13, the lab server, GROMACS 2026.3 CPU, 1CRN + ethanol, a single
  point, n = 1, `tools/validation/f148_modifiers.sh`): against sander
  with the same coordinates, the VDW differs by +0.66 kcal/mol (1.4e-4 relative)
  with `None` and +2.77 (5.9e-4) with `Potential-shift`; the EEL, −0.53 (1.5e-5)
  against −1.01 (2.9e-5). Detail in ANALISIS F148.
- `run_gromacs.sh` calls `gmx grompp` **without `-maxwarn`** (F148): it used to
  carry `-maxwarn 2`, which covered up any two warnings from grompp.

---

### 5.12 Reproducibility: methods, environment and deposit (2026-09-19)

Three subcommands that do not touch the science but decide whether the work can
be repeated: `mdprep env`, `mdprep methods` and `mdprep bundle`.

**`mdprep env` — the environment fingerprint.** It records three different
things, and none of them replaces the others:

1. **The version AND THE PATH of each binary.** The path is the datum, not an
   ornament: on the GPU station `pmemd.cuda` comes from `~/amber26` (licensed Amber,
   compiled by hand) and **not** from the conda environment, so a `conda list`
   does not show it. tleap, antechamber and parmchk2 cannot report their
   version, and are reported by that of AmberTools with a note that makes it
   clear.
2. **The complete environment**: `conda env export --no-builds` (readable) and
   `conda list --explicit` (exact, with the URLs).
3. **mdprep's own version**: the repo lives without git, so there is no commit
   to cite. The **sha256 of each source file** and a combined digest are used,
   which fulfil the same function: two runs with the same digest ran the same
   program.

Plus the hardware and the GPU with its driver, which in pmemd.cuda affect even
the stability. It also writes an `Apptainer.def`, which says explicitly that
**licensed Amber cannot go inside the image** — it is paid-licence — and how to
mount it from outside.

**`mdprep methods` — the methods section.** It is written by reading what the
pipeline **recorded while it was running**, instead of reconstructing it from
memory, which is where the mistakes are made. Hence the corollary: **a stage
that does not record a datum in the `extra` of `state.json` erases it from the
manuscript**. `s05_dock` records `seed` (the base seed of the series, from which
`dockparams.run_seeds` derives the others), `seed_effective` (that of the
winning run) and `exhaustiveness`; without that the docking paragraph kept quiet
about the seed (F212). Two rules that are not broken:

- **Only what is recorded is asserted.** What is missing comes out as a clearly
  visible `[TO BE COMPLETED: ...]`, never as a default. A methods section that
  says «Langevin» because that is the default, when the run was with Berendsen,
  is worse than a gap.
- **Only the references of what was used are cited.** If there was no MM/GBSA,
  Miller is not cited.

It comes out in English by default (`--lang es` for Spanish) because of where it
gets pasted: a manuscript.

**The build table and its three gaps** (`mdprep/armado.py`, F225/F226). The
table that goes into the supplementary material (`ARMADO.json` + Markdown inside
`METODOS.<lang>.md`) cannot put three different things in the same box, because
two of them are false statements about the system:

| state | what it means | in the JSON | in the Markdown |
|---|---|---|---|
| not recorded | the datum should be in a file and is not: **debt** | `faltantes` | «no registrado» / «not recorded» |
| none | the stage measured it and the answer is zero (`[]`, `{}`): **result** | `ninguno` | «ninguno» / «none» |
| not applicable | the question makes no sense for this system | `no_aplica` | «no aplica» / «not applicable» |

The footer of the table names **only** those in `faltantes`, which is exactly
what those rows say (before, an empty list came out as «not recorded» and on top
of that did not appear in the footer: the table contradicted its own footer). To
say «not applicable» a **positive signal** is needed that the stage ran and
decided there was nothing to record — today, the `ion_model` key present and
empty in tleap's `extra`, which is how `s09_tleap` writes «this system has no
crystal metals» —; without that signal the datum really is missing and the row
says so.

**`mdprep bundle` — the deposit.** It gathers what is needed to **repeat** the
work: inputs, topology, all the `.in` files (including those of each replica
with its seed already substituted), the state, the analysis and the environment
fingerprint. With a SHA-256 of each file in `sha256sum -c` format, a
`CONTENIDO.md` that explains what each thing is for and a `zenodo.json` ready
for the form with the gaps marked.

`--force` replaces a previous deposit, but it only deletes a folder that
`bundle` itself made (it carries the `.mdprep-bundle` marker or, if it predates
the marker, `CHECKSUMS.sha256`). It aborts if `--bundle-dir` is the work dir, a
folder that contains it or one with a `state.json` of its own: with
`--bundle-dir .` the `rmtree` took the whole system away (F348).

The trajectories are left **out by default**: in 3ZDN they are 51.1 GB against
59.7 MB of everything else, and with the topology, the `.in` files and the seeds
the MD is run again identically. `--include-trajectories` adds them. The **final
coordinates** (last production restart of each replica, never a `.rst.tmp`) go
in always, in `coordenadas_finales/`.

The **docking goes in whole** in `docking/` (F214): `lig.sdf`, the `.pdbqt`
files (receptor, ligand, poses of the chosen box and of each independent run)
and `dock_candidates.json`. They are KB and without them the docking cannot be
redone or verified from the deposit, only its numbers read.

The **starting structure** goes in `entrada/`, labelled as the pipeline's input
and not as one more of the intermediate `.pdb` files. Since F224 `separate`
leaves it copied in the work dir (`entrada.<ext>`, recorded in
`state.json[separate].extra.structure_copy`) and the bundle uses that copy. For
a system built **before** F224 only the path it was run with is left
(`state.json[separate].args.structure`), sometimes relative to a directory that
no longer exists: that path is tried, next to the work dir and inside it, and if
it does not turn up the bundle says so with a WARNING and the name that is
missing, instead of keeping quiet (F214). What is not there cannot be recovered:
the fix applies to the new runs.

The **other inputs given by path** follow the same pattern (F219, module
`mdprep/insumos.py`): `--ref-pdb` → `ref_param.<ext>` (copied by `param`, which
computes the charges against the copy and records `ref_pdb_copy`/
`ref_pdb_original` in its `extra`; `ref_pdb` also goes into
`STAGE_ARGS["param"]`, so changing it re-runs the stage), `--cofactor-map` →
`cofactor_map.<ext>` (copied by `assemble`) and `--config` → `config.<ext>`
(copied when the context is built). Each copy carries a `<stem>.origen` with the
original name, and the bundle takes the three of them and the `.origen` files to
`entrada/`.
For `ref_pdb` and `cofactor_map` (`insumos.POR_FLAG`) the path identifies
nothing: on re-entry **the copy in the work dir** is inherited, not the path
typed on the console (which, being relative, would resolve against another file,
F230), and the «change» is decided **by content** against the hash the stage
recorded of the copy in its `inputs` (not against whatever is on disk today).
When `param` reuses the library, `charges_from_ref_pdb: false` states that the
charges did not come from that geometry. `--config` is copied only when
preparing (`all`, the stages and each system of `batch`/`pool`, F377).
F232 extends the same to the protein given by path: `--protein` →
`protein_input.<ext>` (copied by `protonate`, which runs pdb2pqr against the
copy and records `protein_copy`/`protein_original`) and `--protein-h` →
`protein_h_input.<ext>` (copied by `recprep`, `protein_h_copy`/
`protein_h_original`). Both go into `STAGE_ARGS` (`protonate`, `recprep`)
and into `inputs.BY_FLAG`: they are inherited as the copy and compared by
content.

The deposit is **public and carries no user names** (F211): the home of every
absolute path is rewritten as `~` throughout the package, before `CONTENIDO.md`
(which records sizes) and `CHECKSUMS.sha256` (which hashes the already sanitised
file), and after `ARMADO.md` (which is built from the system's files). What the
path contributes — which installation each binary came from — is kept.

**Build table (`mdprep/armado.py`).** The checklist of *Commun. Biol.*
6:268 (2023), doi 10.1038/s42003-023-04653-0, asks for a table with box, number
of atoms, protonation, restraints, cutoff, thermostat, barostat and versions.
`tabla_armado()` builds it only from files: `validation.json` (waters, ions,
salt, charge, box), the prmtop (NATOM, `BOX_DIMENSIONS`, a count of the
alternative protonation names of ff14SB in `RESIDUE_LABEL`), `state.json` (force
fields, pH, forced values, thermostat, seeds) and the `&cntrl` of each `.in`
(type, steps, dt, T, ntt, barostat, cut, restraint_wt and mask per stage). What
is missing goes to `faltantes`, never to a default. It is written by `methods`
(`ARMADO.json` + a section in `METODOS.<lang>.md`) and by `bundle`
(`ARMADO.json` + `ARMADO.md`). With the same reading, the methods text takes the
cutoff from `md.in` and the restraints from `mini*.in` (if they are not there,
from the template and from `s11_mdinputs.PESOS_MINI`, which is what md-inputs
writes), instead of literals in the text.

The JSON always keeps the internal vocabulary (`minimizacion`,
`campos_de_fuerza.modelo_iones_metalicos`); the **translation is of the Markdown
only**, and `_NOMBRES` has to be complete in both languages: a key without an
entry falls back to the internal name, in Spanish, and `METODOS.en.md` comes out
half and half (F213). The generic test that protects this walks the keys that
`tabla_armado` emits, so it covers the rows that are added later. The versions
table is emitted **only** by `markdown_armado`: the «Computing environment»
section of `methods` carries what that table does not bring (Python modules,
digest of the code, GPU) (F215).

---

### 5.13 Binding modes, redocking, GaMD and predicted structures (2026-09-19)

**`mdprep modes` — how many distinct binding modes there are.** Vina returns 20
poses, but those are not 20 modes: very often they are the same pose moved half
an ångström. They are grouped by RMSD and how many there really are is reported.

Two decisions that make the number mean something:

- The RMSD is computed **with symmetry** (`rdMolAlign.CalcRMS` does the
  matching, so a phenyl rotated by 180° does not count as another pose) and
  **without superposition** (the poses are already in the receptor's frame;
  aligning them first would measure the shape of the molecule and not where it
  is).
- **Leader clustering**, not hierarchical: the best-scoring pose that is not yet
  assigned is taken, everything within the threshold is absorbed, and it is
  repeated. It is deterministic and the representative of each mode is its best
  pose.

Seeding is done with the pose of **best reactive geometry** of each mode, not
with the best-scoring one: within a mode the poses are less than 2 Å from one
another, but Vina's score knows nothing about the reaction. And a
`correr_modos.sh` is written with one `mdprep all --use-pose K` per mode, with
the arguments of the original system taken from `state.json` so that the modes
are comparable with each other.

**`mdprep redock` — does the docking reproduce a known pose?** It compares the
poses against the co-crystallised ligand (or an external reference) with the
same symmetric RMSD and without superposition. Below 2 Å it is counted as a hit.

The caveat goes next to the result and is half the value of the subcommand: this
is **self-docking**, a weak test. The box is centred on the ligand that is being
looked for and the protein is in the conformation it adopted with that ligand
inside. Getting it right proves nothing about a new ligand; **getting it wrong
does prove that you should not trust it with one**. It also distinguishes the
case in which the protocol *finds* the correct pose but *does not rank it
first*: searching well and scoring well are two different things, and there
choosing by affinity would mean choosing the wrong pose. Since F144 it also
compares the InChI stereo layers (`/b`, `/t`, `/m`) of the docked ligand with
those of the reference (stereo from the coordinates) and warns if they are
different stereoisomers (`estereo_coincide` in `redock.json`): in the Astex set,
1GPK and 1OF6.

**`md-inputs --gamd` — Gaussian accelerated MD.** It writes `gamd.in`
**separately** from `md.in`, not in its place: a conventional run and a GaMD one
answer different questions. The three chunks go in the obligatory order (cMD to
gather statistics → equilibration of the boost, which is not measured →
production with the boost fixed), and `ntcmd`/`nteb` are rounded to multiples of
`ntave` because otherwise pmemd trims without warning. It is run by hand with
`gamd.repN.in`, one per replica with a concrete `ig` (the rule of
`mdprep/seeds.py` with `k` = last chunk + 1, raised above the `ig` of heat/eq
and of the chunks, recorded as `gamd.seeds`); `gamd.in` is left as a template
with `IG_PLACEHOLDER` (F493: the README told you to run it as it was).

What matters is written in `GAMD_LEEME.md` and repeated in the log: **the
trajectory is not in the Boltzmann ensemble**. Any population measured on it —
the %NAC included — is biased, and `mdprep analyze` would give biased numbers.
The reweighting (cumulant expansion, Miao 2014) is **not** done by mdprep, and
saying so is more honest than doing it half-way.

**`--trim-plddt` — predicted structures.** In an AlphaFold/ESMFold PDB the
B-factor column **is not a B-factor: it is the pLDDT**. Numerically it looks the
same, so nothing fails; it is simply that everything which interprets B-factors
is reading something else. `separate` detects it on its own (a conservative
heuristic: everything in [0,100] and more than half above 70), reports the
distribution by ranges and names the worst residues.

With `--trim-plddt 50` it trims **only the tails**. A low-confidence stretch in
the middle of a chain is not removed: it would split the protein in two, which
is the same decision that a crystallographic gap raises (`--on-gaps`). The
original is left in `full.pdb.pre-trim`.

---

### 5.14 Modified amino acids in the chain (2026-09-26)

**The defect it closes.** A modified residue of the chain (LLP, SEP, KCX,
MIO, TPQ…) comes in the PDB as `HETATM`. `s01_separate` kept the
`ATOM` records and discarded the rest with a warning, so the residue
**disappeared from the chain**: with the default `--on-gaps warn`, tleap joined
the neighbours with a stretched peptide bond; with `--on-gaps ter`, the chain
was left cut at the active site; and `--on-gaps model` did not save it, because
PDBFixer runs before separating, when the residue is still there. In a
transaminase that means losing the catalytic Lys along with the PLP.

**Design rule**: a modified residue of the chain is **never** discarded
silently; if there is no way to handle it, it aborts with the ways out in the
message (the same criterion as with metals, §13.1).

**Detection** (`modres.detect`), three ways and one is enough: `_chem_comp.type` =
*peptide linking* in the mmCIF; the `modres.py` catalogue; or a real peptide
bond (C···N < 1.75 Å) with a neighbour of the same chain. It runs **before** the
split and **after** `--chains`, so as not to abort over a residue of a chain
that is going to be discarded anyway.

**Catalogue**: 32 residues with their parent amino acid, the enzyme families
where they are catalytic, their protonation variants **with the citation** and
their reactive atoms. Five policies: `amber` (published AmberTools parameters),
`convertir` (MSE→MET), `revertir` (artefacts: CME, CSX), `parametrizar` and
`manual` (SEC: GAFF2 has no selenium).

**The parameterisation recipe** (`modres_param.py`), which is AMBER's standard
one, with RESP HF/6-31G(d) charges computed with Psi4 (§5.18) and ABCG2 as the
fallback:

1. the residue from the crystal + ACE/NME caps with the atoms of the **real
   neighbours** (CA/C/O of the previous one, N/CA of the next): the geometry of
   the junction is not invented;
2. chemistry from `_chem_comp_bond` + valence rules + the catalogue's
   **variant**. If the charge does not come out as the one the variant declares,
   it **aborts**: it means that entry's CCD describes a different chemistry;
3. `antechamber` on the capped molecule (`-j 5 -dr no`): GAFF2 types and
   fallback ABCG2 charges, which the RESP replaces if the QM comes out right;
4. **backbone to ff14SB**: N, H, CA, HA, C, O take the types (N, H, CX, H1, C,
   O) and the **parent's charges read from `amino12.lib`**, not from a copied
   table. The difference from the integer charge is spread over the side chain
   and reported (in the LLP of 7XG6: −0.060 e over 36 atoms);
5. `parmchk2 -a Y` **and it is filtered** (see below);
6. `tleap` with `head`/`tail`/`connect0`/`connect1` and `restype protein` →
   `.lib`;
7. it is stored in `<biblioteca>/residues/<KEY>`, with the **recipe version** in
   the key.

**Two traps that cost one correction each** (both appeared while running, not
while reading):

- **`parmchk2`'s `frcmod` has to be filtered.** It also writes the *pure* ff14SB
  terms (`C-N`, `C-CX-N`, `X-CX-N-X`…) with GAFF2 values. A frcmod like that,
  loaded after `leaprc.protein.ff14SB`, **redefines the peptide bond of the
  whole protein** and nothing fails: measured, `C-N` would go from
  490 kcal/mol and 1.335 Å to **317 and 1.397 Å**. Only the terms with at
  least one GAFF type (lower case) are kept. In the LLP 87 terms are discarded;
  in the MIO, 42.
- **The caps' methyls are typed `CX`, not `CT`.** They are the CA of the real
  neighbour, which in ff14SB is CX. With CT, `parmchk2` generated `CT-C-ns` and
  then tleap looked for `CX-C-ns` and aborted with *"Could not find angle
  parameter"*. The MIO of 3CZO brought it to light; its head is N1 and its tail
  C3 (not N/C).

**Integration with the rest of the pipeline**: `protonate` accepts `--res-state`
on the phosphorylated ones (SEP↔S1P, with the OH→OG renaming that Y1P requires)
and puts on them the H that pdb2pqr cannot put, only for the docking receptor;
`tleap` loads whatever `leaprc` are needed and the library's own `.lib`;
`analyze` counts them **as protein** (otherwise each one split the chain into
two stretches and the backbone RMSD was ill-defined); `methods` writes the
sentence with the caveat that the combination is not a jointly fitted set.

---

### 5.15 From the reaction to the geometry (2026-09-26)

**The problem.** The reaction coordinate was put together with five loose flags
(`--cof-reactive`, `--lig-reactive`, `--reactive-pair`, `--nac-triplet`,
`--nac-angle`). Worse: `--lig-reactive` asks for the **name** of the ligand atom
(the `C7` of 3ZDN), which does not exist until `ligprep` runs RDKit and names
the atoms — that is, to ask for the right geometry you had to have run the
pipeline first.

**`--reaction NOMBRE`** describes the chemistry and everything follows from it.
Eleven biocatalysis reactions, each with its criteria, its thresholds and
**its citation** (`reactions.py`; 16 references verified against PubMed on
2026-09-26).

A `Site` can be in three places: the **cofactor** (the atom comes from the
species table of `cofactor_aliases.py`: C4N in NADPH, N5 in flavin), the
**ligand** (by **SMARTS** pattern, which is what avoids having to know the
name) or a catalytic **residue**.

**Resolution in two phases**, and the first one is not a detail: the cofactor's
reactive atom is **also** the one that centres the docking box. Without
resolving it before `_resolve_center`, 3ZDN aborted with *"no se hallo el atomo-centro
'C4N'"* — the NADPH default applied to a flavin. So:

- **early** (before centring): cofactor + ligand + `--center-atom`;
- **later** (once the centre is known): the catalytic residues, which need
  coordinates.

It ends up in `reaction.json`, which is read by `placepose` (reactive atoms),
`analyze` (reactive pair, angle) and `methods` (the sentence and the citations).

**What it does NOT do, deliberately.** It does not choose silently:

- if the SMARTS matches on different atoms, it **aborts** and asks for
  `--lig-reactive ÍNDICE`. The substrate of 3ZDN has two carbons α to nitrogen
  (C8 and C11) and only the aminal is the reactive one; keeping "the nearest
  one" would bias the pose selection towards the answer you want;
- if there are several candidate catalytic residues within less than 2 Å of
  each other, it **aborts** and asks for `--catalytic-residue TYR=A:152`. When
  there is only one it takes it, but with a warning that says *VERIFICALO*;
- if the **redox state** does not add up (asking for `imine-reduction` with NAP,
  which is oxidised NADP⁺), it aborts explaining the NAP/NDP difference.

**A side effect that is worth it on its own**: when the main criterion is
against a **residue** and not against a cofactor (lipases, nitrilases,
transaminases), `placepose` can measure the reactive distance against that
residue, so **`--select-by distance` works in apo mode as well**, instead of
depending on Vina's score, which in 3ZDN does **not** distinguish the productive
mode (§12.10).

---

### 5.16 Covalently bound cofactors (2026-09-26)

**The case.** In many oxidases the flavin is bound by a covalent bond to
a residue: 8α-histidyl-FAD (vanillyl alcohol oxidase, MAO-B, cholesterol
oxidase), 8α-cysteinyl-FAD (mammalian MAO A/B), 6-S-cysteinyl-FAD
(trimethylamine dehydrogenase), bicovalent (berberine bridge oxidase), and
outside the flavins the lipoyl-Lys and the biotinyl-Lys. Treating them as a
loose cofactor leaves the residue with a hydrogen it does not have and lets the
cofactor dissociate during the MD.

**Detection**: only from the mmCIF's `_struct_conn` (`conn_type_id = covale`).
**Never from the geometry**: a short contact is not a covalent bond, and
confusing the two would create an invented one.

**THE DESIGN DECISION: a single unit.** There are two ways to make a covalent
bond between tleap units:

- *(a)* **two units + `bond`**, like disulfide bridges. The problem is that the
  parameters of the crossing — the bond, the angles and the dihedrals that go
  through it — do not exist in any set, and **`parmchk2` cannot generate them
  because it never sees the two molecules together**. They would have to be
  written by hand, or worse, tleap would be left to take them by analogy
  without warning.
- *(b)* **a single unit** with the residue and the cofactor inside. The crossing
  stays inside the molecule: the charges are computed on the real species and
  `parmchk2` generates the crossing parameters like those of any other bond.

mdprep does *(b)*, and the adduct comes in through the same machinery as a
modified amino acid (§5.14): ACE/NME caps with the real neighbours, backbone
retyped to ff14SB, side chain — which here includes the whole cofactor — with
GAFF2 and RESP charges (ABCG2 as the fallback),
filtered `parmchk2` and a `.lib` with head and tail. Measured on 1VAO, the
crossing comes out with its bond (`na–c3`, 1.464 Å), **5 angles and 13
dihedrals**.

Consequences, all of them stated on the console: the cofactor stops being
extracted to `cof_<chain>.pdb` and being parameterised separately; the `analyze`
masks are the adduct's (`FHI@N5`); and the box centring looks for it inside the
protein.

**TWO FINDINGS, both silent:**

- **F43 — the tautomer has to be shifted.** The HIS `_chem_comp_bond`
  describes **one** tautomer: `ND1=CE1` double, with the H on NE2. If the
  cofactor binds to **ND1** (the 3D2H case), that nitrogen ends up with four
  bonds and the valence rules read it as an **imidazolium (+1)**: the adduct
  came out with charge **−1 instead of −2** and nothing failed. The real
  chemistry is that when a nitrogen of the imidazole is substituted the tautomer
  shifts — the double bond moves to the other side and the H of the other
  nitrogen leaves — leaving a **neutral** N-substituted imidazole.
  `covalent.shift_tautomer()` does it for any N=C–N amidine motif
  (histidine, adenine, the guanidine of an Arg). With the fix, 1VAO (bound
  through NE2) and 3D2H (bound through ND1) both give **−2**.
- **F44 — the charges, on the crystal geometry.** `antechamber` optimises the
  geometry in the **gas phase** before computing the charges. For a small
  molecule it makes no difference; in a large polyanionic cofactor the two FAD
  phosphates fold onto the rest looking for hydrogen bonds that do not exist in
  the protein, and the charges come out of that artificial conformation.
  Measured on the 1VAO adduct (111 atoms): the optimisation went down by
  **31 kcal/mol** — that is the folding — and was **still running after 45
  minutes**; the single point on the crystallographic geometry takes **4
  seconds**. From `SQM_SIN_OPTIMIZAR = 90` atoms upwards `sqm maxcyc=0` is used,
  it is declared in the methods and it is changed with `--modres-sqm-maxcyc`.
  The library key distinguishes the two forms (suffix `sp`) and the recipe went
  up to **3**.

**Bicovalent (F78, 2026-10-13).** If the cofactor is bound to two residues that
are separate in the sequence, a single unit is impossible: the whole stretch in
between would have to go inside it (in 3D2H that is **62 residues**). Until
2026-10-13 it aborted and offered `--covalent-link` to model only one of them;
that left the other bond at 1.76 Å **with no bond** (F78). Now:
- the cofactor is fused with the FIRST residue (unit `FBC`) and the second one
  stays as another unit of the chain (`covalent.second_unit`: `CYS` → `CYF`),
  joined with `bond` via `enlaces.json` (type `cofactor_covalente`);
- `modres_param.merge` builds ONE parameterisation molecule with the two
  pieces capped and joined (without the H of the C6 or the HG; the names of the
  second one carry the suffix `Q`). antechamber, parmchk2 and the RESP run on it;
- the RESP fixes the N/H/C/O backbone of both residues to ff14SB (the Cys with
  that of CYX, a thioether), the four caps to zero and the second unit to its
  integer charge; the first is fixed by the total charge (no redundant
  restraint). With `--am1bcc`, `charges_per_segment` spreads the correction per
  residue;
- `--covalent-link` on a bicovalent one aborts.
- the improper of the aromatic C that receives the S (`ca-ca-ca-ss`), which
  GAFF2 does not carry, is taken from `ca-ca-ca-c3` in gaff2.dat
  (1.1 kcal/mol, the one for all explicit aromatic substituents), read from the
  file; parmchk2 put the generic `X -X -cc-X` (10.5). Since F126 it is applied
  to **all** the cofactor–protein crossings (`plan_crossings`), not only to the
  second one: the C6 of a monocovalent 6-S-cysteinyl, or of the fused Cys, was
  left with 10.5. An earlier library entry that still carries it warns when it
  is reused.

**The second residue (F125, 2026-11-12).** Which residue stays separate no
longer depends on "it is a Cys" but on a table, `covalent.SECOND`: (resname,
atom) → (ff14SB parent of the backbone, integer charge). Today: Cys `SG` → CYX,
His `ND1` → HID, both with charge 0 (the His through `NE2`, which would be HIE,
was left out in the review: it has no real structure behind it). The parent is the ff14SB
unit with the same side-chain chemistry once the bond replaces the H; its N/H/C/O
charges are read from `amino12.lib`. With nothing requested, the Cys stays
separate (if there is none, the supported one); `--covalent-fuse CADENA:NUM`
chooses the one that is fused. If the one that stays separate is not in the
table, `separate` aborts with the alternative partition if there is one, or
`--no-covalent`.
- The two pieces are built with the atom of the other unit as a
  **substituent** (`construir(sustituyentes=)`): an atom of the real element,
  in its crystal position, which is removed afterwards. That way the protonation
  rules see the substituted atom — the H that the bond replaces is not put on,
  and an imidazole bound through the ND1 shifts its tautomer (F43) and comes out
  neutral — instead of assuming that the atom carries exactly one H to remove
  (with the His, the ND1 of the CCD's tautomer has none). The docking
  receptor's H use the same construction.
- **Real scope, surveyed in the PDB** (RCSB, covalent `_struct_conn` of the
  flavins, bilins, PLP, biotin, lipoate, phosphopantetheine, PQQ and retinal,
  2026-11-12): the 52 entries with a flavin bound to two residues are all
  **8α-N1-His + 6-S-Cys** (BBE, GOOX, AknOx, Dbv29, TamL, ChitO, THCA synthase,
  Phl p 4…); the doubly bound bilins (PEB, PUB, DBV, BLA) are
  **Cys + Cys**. No metal-free cofactor has a second residue other than
  Cys or His; the only ones (Asp/Glu/Met of the MPO/LPO hemes) are hemes, which
  go through `mdprep mcpb`. That is why Tyr, Ser, Thr, Asp, Glu and Lys do not
  go into the table: there is no real structure against which to verify them.
- Verified on 3D2H with both partitions (ANALISIS F125): the usual one
  gives exactly the same coordinates, types and charges as the F78 run
  (only the numbering of the `FBC` H changes), and with
  `--covalent-fuse A:166` (Cys fused, His separate as `HIF`) the joint
  molecule is the same, `FBC` −2.0000 / `HIF` 0.0000 and `validate` OK.
- With RESP (the default) the fuse partition also gives FBC −2.0000 / HIF
  0.0000, `validate` OK and both bonds stable after 1000 steps of
  minimisation (C6–SG 1.798 Å, C8M–ND1 1.479 Å), but it **changes the charges
  near the bond that is cut** with respect to std: up to 0.82 e on the C8M and
  0.38 e on the H of the His CB (with ABCG2 they were ≤ 0.04 e). It is the
  integer-charge restraint of the separate unit, which in RESP enters the fit.
  That is why the default is still the Cys separate (the partition verified in
  F78) and `--covalent-fuse` is for when there is a reason.

**Doubly bound bilins (F433/F434, 2026-11-27).** The bilins of the
phycobiliproteins hang from the chain by a thioether between the `SG` of a Cys
and the exocyclic C3′ of ring A (`CAA`), and those of the phycoerythrins carry a
**second** one on the C18′ of ring D (`CAD`). They come in through the same
adduct machinery, with three differences of their own:

- **The bond is an ADDITION, not a substitution.** The thiol adds across the C=C
  of the side chain and saturates it. The CCD describes the **free**
  chromophore, so PEB and DBV carry `CAD=CBD` double (and DBV also `CAA=CBA`):
  what was being parameterised was an sp² **vinyl sulfide** with **two H
  fewer**, and the formal charge does not change, so nothing aborted (F433). The
  rule is **declared per entry** (`Linkage.saturates`), not deduced: in the
  6-S-cysteinyl-FAD the S comes in on an **aromatic** carbon and there the same
  linkage **substitutes**. Measured on the real molecule of 1XG0: with the rule,
  `CAD` 1 H and `CBD` 3 H, 61 H in the joint molecule; without it, `CAD` 0 H,
  `CBD` 2 H and 59 H, with the same charge −1.
- **The partition is deterministic**: the Cys of **ring A** is always the one
  fused, which is the canonical attachment and the only one the singly bound
  ones have. Both bonds are Cys-SG, so `SECOND` tied and the order of the
  `_struct_conn` decided; F125 measured that with RESP that is worth up to
  0.8 e near the bond that is cut. The unit of the bicovalent adduct is `BBC`
  (`FBC` means flavin).
- **The chromophore's protonation state is not in the crystal**, and here — unlike
  the heme and the Fe-S — there **is** a default with a source:
  `--bilin-state {protonated,neutral}`, default `protonated` (the **four**
  pyrrole N with H, a cationic core, two ionised propionates → adduct **−1**),
  with a console warning citing the source and a sentence in `methods`. Corbella *et
  al.*, *PCCP* 20 (2018) 21404 (doi:10.1039/c8cp02541j) give **pKa > 8** for the
  pigments that interact with a Glu or an Asp — which is where the doubly
  bound ones fall — and **> 7** for those that do not, validated against spectra
  measured from pH 4.0 to 9.4, and conclude «preferential population of the
  fully protonated state … regardless of the specific type of pigment and local
  protein environment». Two caveats that also go into the console warning: the
  pH range they analyse is that of the lumen («pH ~5-7»), not mdprep's 7.4, and
  for a bilin with no anionic counterion they themselves admit «some minor
  fraction … in their deprotonated form». That «fully protonated» means four N-H
  is settled by Rockwell *et al.*, *Biochemistry* 54 (2015) 2581
  (doi:10.1021/bi501548t) by NMR; as **secondary support, and from a different
  architecture** (its second thioether is on the C10 of the methine bridge and
  is photolabile, Burgie 2013) there is Ulijasz *et al.*, *JBC* 284 (2009) 29757
  (doi:10.1074/jbc.M109.038513), with the caveat that its structural assignment
  was superseded by Burgie *et al.*, *Structure* 21 (2013) 88
  (doi:10.1016/j.str.2012.11.001). `neutral` is the tautomer the dictionary
  itself carries (PEB at `NB`, PUB and DBV at `NC`); mdprep does not move it to
  another ring. The name of the state goes inside `plan["variante"]`, so it
  enters the library key: two species with the same connectivity do not share an
  entry.

Only **PEB, PUB and DBV** are there, the three of them verified against the
`_struct_conn` of 1XG0. The other codes are left out for two different reasons,
both measured on their CCD (corrected in **F437**): in **CYC** and **BLA** the
atoms `CAA`/`CAD` are the **propionate** methylenes (`CAA-CBA-CGA`, carboxyls
`CGA`/`CGD`), so the same entry would put the bond on the wrong atom;
**M1V** uses the **same** convention as PEB/PUB/DBV (propionates on
`CAB`/`CAC`) and is left out only because there is no structure against which to
verify its attachment atom.

And **BLA has a hole of its own (F437)**: its exocyclic chains are the vinyls
`CAB=CBB` and `CAC=CBC`, and biliverdin is bound by a thioether to a Cys
in every bacteriophytochrome. As it was not catalogued, `detect` let it
through with a generic warning and the vinyl sulfide of F433 came out, silently.
`covalent.check_addition`, called from `plan_bonds` for both crossings,
**aborts** when the combination is not in the catalogue and the cofactor atom
is a carbon with a non-aromatic **C=C**. The two exclusions -that the double
bond is not aromatic and that the partner is a carbon- are the ones that avoid
the false positives: the C6 of the flavin and any acyl linkage (the C=O of an
amide or a thioester, the C=N of a Schiff base), where the bond
**substitutes** instead of adding. The guard runs in `param` and in `protonate`,
which are the stages that build the molecule, not in `separate`.

And a new cut in `separate`: two **different** cofactors bound through the same
type of linkage would fall into the **same unit** (in PE545, 1XG0, the α chains
carry DBV and the β ones PEB, both through `CAA`). They are different molecules
and mdprep has one parameter set per unit, so it aborts and offers `--chains` or
`--no-covalent`.

**Nothing to correct in the `c3-ss` crossing** (measured, 2026-11-27, on the
real Cys50-PEB250-Cys61 adduct of 1XG0: 65 heavy + 61 H). The improper fix of
F78/F126 **does not apply**: the molecule does not have **a single** `ca` atom
(the pyrroles type as `cc`/`cd`/`ce`/`c2`/`na`/`ns`) and both crossings are
`c3–ss`. The thioether itself is well covered by GAFF2: the `c3-ss` bond and the
five angles (`c3-c3-ss`, `c3-ss-c3`, `h1-c3-ss`, `c5-c3-ss`, `ce-c3-ss`) come
out with no penalty. What is weak are the **torsions around the
C3′(sp³)-C(ring)**, which parmchk2 fills in by generic analogy: `h1-c3-ce-c`
411, `h1-c3-ce-c2` 324, `c3-c3-ce-c2` 223 and `ss-c3-ce-c`/`ss-c3-ce-c2` 136
(the penalty comes from the `ce`, not from the `ss`). The most expensive
improper is 40.3, below the threshold. mdprep already warns about each one above
`HIGH_PENALTY` and the way out is `--modres-frcmod` with a QM scan; no value is
invented.

**A note on the citations.** `mdprep methods` dumps these references into a
publishable section, so a half-done one is worse than none: the lipoyl-Lys and
the biotinyl-Lys deliberately remain **without a citation**. The seven that are
there (Mewies 1998 for the flavins and the six of the bilins) are verified
against PubMed; the DOIs of the two JBC papers from the 80s, which PubMed does
not carry, were read from the Crossref registry. There are three tests that
protect it (`test_no_dangling_citation_in_the_three_catalogues`,
`test_no_citation_is_dead_weight` and
`test_every_citation_has_a_doi_or_full_reference`).

---

### 5.17 How to move up from AM1-BCC to HF/6-31G\* (revised on 2026-09-27)

> **The next day this was implemented**: mdprep computes RESP HF/6-31G(d)
> itself (§5.18). This section stays as what it is, the review of what is out
> there and why the chosen path was chosen.

mdprep's fallback is **GAFF2 + ABCG2** (AM1-BCC), a fast approximation to the
RESP charges. For KCX, MIO, TPQ and the His–FAD adduct **there is nothing better
published** (see `published/residues/README.md`), so if those residues carry the
result, the alternative is to compute them at ff14SB's own level: **two-stage
RESP on the HF/6-31G(d) electrostatic potential**, which is Cornell *et al.*'s
charge model and the one ff94 → ff14SB use.

**The two tools, both alive and verified on 2026-09-27:**

| | **R.E.D. Server Development / PyRED** | **Psi4 + PsiRESP** |
|---|---|---|
| what it is | web service of Dupradeau's group (UPJV) | two conda-forge packages |
| where it runs | on their cluster, with **their** Gaussian/GAMESS-US/Firefly licence | on the GPU station |
| charge model | `RESP-A1` = **HF/6-31G(d)//HF/6-31G(d)**, 2-stage RESP, qwt = 0.0005/0.001 — literally ff14SB's | whichever one it is asked for; the protocol has to be built |
| ACE/NME caps | `MOLECULE1-INTRA-MCC = 0.0 \| … \| Remove`: it restrains them to 0 and **removes them**, which is the rigorous way of leaving the central fragment with an integer charge | `ChargeSumConstraint`, equivalent |
| atom types | it assigns them on its own, with a 20-year-old AMBER/GLYCAM dictionary; the demo5 tutorial shows how to ask for **ff14SB** (CX for the Cα, C8 for the side chain's CH₂) | it does no typing |
| missing parameters | it generates the `frcmod` | no; `parmchk2` is still needed |
| output | library in Tripos `mol2` + parameters | charges only |
| limits | **250 atoms** per molecule, 21 days of wall time, results for 5 days (public account) or 20 (registered); Gaussian only with an academic account | the machine's |

**PyRED wins if the work is done by hand**: it does all three things — charges,
ff14SB types and `frcmod` —, the 250-atom cap leaves nothing out (the largest
one we have is the **111**-atom adduct) and the protocol is the force field's.
But it is a web service with file upload and a queue wait: it cannot be put
inside a pipeline.

**To automate it, Psi4 was chosen** (§5.18), with one difference from
what had been noted here: **PsiRESP is not used**. Its conda solver drags in
an old stack that does not coexist with anything (the `conda create` fails), and
above all it is not needed: the RESP fit is done by AmberTools' `resp`, which is
**the** program the AMBER charges were derived with. Psi4 is left only for the
ESP, which is the one thing AmberTools cannot compute.

**Two things not to lose when moving over:**

- **The geometry.** PyRED optimises in the gas phase by default, which is
  exactly what F44 showed ruins a polyanionic cofactor (the phosphates fold).
  For the adduct you have to use `OPT_Calc = OFF` and give it the crystal
  geometry, just as we do today — the tutorial itself does it in its second job.
- **The protonation state** is still a decision with literature behind it
  (the `modres.py` catalogue), not something the level of theory settles.

**How the result would come into mdprep, without touching code**: the `.frcmod`
it returns is passed with `--modres-frcmod LLP=...` (it is loaded after ours,
so its terms win) and the library is left in `published/residues/`
with its entry in `index.json`, marking `parametrizado_por` with the tool
and the level of theory instead of `"mdprep"`.

**References** (all three verified):

- Vanquelef E, Simon S, Marquant G, Garcia E, Klimerak G, Delepine JC, Cieplak
  P, Dupradeau F-Y. *R.E.D. Server: a web service for deriving RESP and ESP
  charges and building force field libraries for new molecules and molecular
  fragments.* Nucleic Acids Res 2011;39(Web Server issue):W511–7.
  [doi:10.1093/nar/gkr288](https://doi.org/10.1093/nar/gkr288) (PMID 21609950).
- Dupradeau F-Y, Pigache A, Zaffran T, Savineau C, Lelong R, Grivel N, Lelong D,
  Rosanski W, Cieplak P. *The R.E.D. tools: advances in RESP and ESP charge
  derivation and force field library building.* Phys Chem Chem Phys
  2010;12(28):7821–39.
  [doi:10.1039/c0cp00111b](https://doi.org/10.1039/c0cp00111b) (PMID 20574571).
- Wang L, O'Mara ML. *PsiRESP: calculating RESP charges with Psi4.* J Open
  Source Softw 2022;7(73):4100.
  [doi:10.21105/joss.04100](https://doi.org/10.21105/joss.04100).

---

### 5.18 Charge precision levels and our own RESP (2026-09-28)

Two things, and the first matters more than the second.

#### The levels: the most precise one there is, and the one below as the fallback

The residue library stopped being a flat bag. Every entry has a
**level**, and `param` goes through the levels **from most precise to fallback**
and uses the first one it finds stored:

| level | what it is | how much it costs |
|---|---|---|
| `resp` | two-stage RESP on the **HF/6-31G(d)** ESP: the level ff14SB was fitted at | minutes to hours |
| `abcg2` | AM1-BCC/ABCG2 on GAFF2 | seconds |
| `bcc` | AM1-BCC | seconds |

The level is part of the library key (`...-gaff2-resp-...` against
`...-gaff2-abcg2-...`), so they coexist without overwriting each other and
`param` can choose. When it uses the fallback while a higher level is possible,
**it says so**:

```
param: KCX se reusa al nivel 'abcg2' (AM1-BCC/ABCG2, aproximacion rapida a
       RESP). No hay nada guardado al nivel 'resp', que es mas preciso.
       Para calcularlo: volve a correr param con --modres-charges resp (tarda).
```

**RESP is the default** for everything mdprep parameterises — ligand,
cofactor with no published parameters and modified residues — (§5.19);
`--am1bcc` stays on the fallback. If nothing is stored at the `resp` level, it
computes it: the real cost for a ligand is seconds to a minute, and the
expensive one (a large cofactor) is paid only once because it stays in the
library.

**The fallback really works, not just on paper.** The RESP does not replace the
recipe: it **overwrites it at the end**. `_parametrizar` computes the ABCG2
charges anyway — they cost seconds and they give the GAFF2 types along the way —
and only then, if the QM comes out right, replaces them. If Psi4 is absent, if
the SCF does not converge or if the fit fails, the ABCG2 ones stay, the entry is
stored with the key of the **real** level (not the requested one) and the
preparation finishes. Verified on 2AHJ: with the QM failing, both residues came
out at the `abcg2` level without aborting anything.

#### How the RESP is computed

Three programs, none of them ours (`mdprep/resp.py` + `mdprep/resp_worker.py`):

```
Psi4      geometry + SCF HF/6-31G(d) + ESP on a Merz-Singh-Kollman grid
respgen   builds the .respin with the equivalences and the restraints
resp      the two-stage fit (qwt 0.0005 and 0.001)
```

`respgen` and `resp` are AmberTools': **the** programs the AMBER charges were
derived with, not a reimplementation of ours. Psi4 lives in a separate conda
environment (`mdprep-qm`) because it is published for Python versions other than
the main environment's; mdprep talks to it over JSON.

```bash
conda create -y -n mdprep-qm -c conda-forge psi4     # once only
mdprep all --from param --to param -o sys/X --modres-charges resp
```

**The improvement that is not the level of theory.** In the AM1-BCC recipe, the
N/H/CA/HA/C/O charges are computed, then **overwritten** with ff14SB's and the
difference is spread over the side chain: that deforms the side chain to plug an
accounting hole. In the RESP the backbone enters as a **restraint of the fit**,
so the side chain is fitted *against* that restraint and the
`correccion_carga` is **0 by construction**.

**What is fixed and what is not**, which cost a measurement (see ANALISIS.md):

- the two ACE/NME caps, each forced to **sum to zero** separately: that is what
  leaves the residue with an integer charge;
- of the backbone, **only N, H, C and O**. Not CA or HA.

Fixing CA/HA as well forces the CB to compensate: in the sulfinic Cys the CB
went from −0.485 to **−1.182 e**, which is not a force field charge. The CA in
ff14SB **varies** from residue to residue (ALA 0.0337; SER −0.0249; CYS 0.0213):
it came out of the fit, it is not a constant, and copying it from the parent is
inventing a datum. N, H, C and O are practically the same in every neutral
residue, and they are the ones that make the peptide bond uniform.

**The geometry: the crystal's, and it is measured.** The default is `none`
— heavy atoms from the crystal, hydrogens as mdprep built them. It is the same
decision as F44, now checked on a small, neutral residue: on ACE-ALA-NME, with
the input geometry the agreement with ff14SB is **0.049 e** and optimising in
vacuum it worsens to **0.111 e**, taking 9 times longer. The dipeptide in vacuum
folds into an intramolecular hydrogen bond that does not exist in the protein.
`--resp-geometry full` optimises anyway if you want.

> `--resp-geometry h-only` (relaxing only the hydrogens) is implemented but
> **does not work with Psi4 1.11**: its `frozen_cartesian` validator accepts
> only single-digit indices, and the list form, which does pass the validator,
> **segfaults**. mdprep detects it before running and falls back to `none` with
> a warning. Psi4 is not patched from the inside to make it accept what it
> rejects.

#### The validation

On **ACE-ALA-NME**, where ff14SB publishes the answer:

| atom | mdprep RESP | ff14SB | diff |
|---|---|---|---|
| N, H, C, O | exact | — | fixed |
| CB | −0.2319 | −0.1825 | −0.049 |
| HB1/2/3 | 0.0768 | 0.0603 | +0.017 |
| **CH₃ group** | **−0.0015** | **−0.0016** | **0.0001** |

The charge of the methyl **group** agrees to 0.0001 e; what differs is the
internal C/H split, which is exactly what is most sensitive to the detail of the
fit. The two caps sum to zero to 1·10⁻⁶.

#### How much it changes with respect to AM1-BCC

It is not cosmetic. RMS of the difference over the residue's atoms:

| residue | atoms | charge | RMS | max | where |
|---|---|---|---|---|---|
| `CSO` | 12 | 0 | 0.065 | 0.183 | OD |
| `TPQ` | 20 | −1 | 0.123 | 0.293 | C5 of the quinone |
| `CSD` | 12 | −1 | 0.141 | 0.335 | CB |
| `KCX` | 23 | −1 | 0.175 | 0.591 | CG |
| `LLP` | 42 | −2 | 0.201 | 0.711 | C2 of the PLP ring |
| `MDO` | 22 | 0 | 0.257 | 0.652 | CA3 of the MIO |
| `FHI` | 99 | −2 | 0.195 | 0.595 | N3A of the adenine; C6 and C5X of the flavin |

The largest departures fall where AM1-BCC is known to be weak: conjugated rings
and charged groups. In an active site those are exactly the charges that matter.

#### How much it costs

| residue | atoms | time |
|---|---|---|
| `CSO`, `CSD`, `TPQ`, `MDO`, `KCX` | 24–35 | 15–45 s |
| `LLP` | 54 | 4 min |
| `FHI` (adduct) | 111 | ~70 min |

Almost all the time is the ESP, and the default grid (6 points/Å², four layers)
is generous: redoing the fit with half the points the charges change by
**0.008 e** (ANALISIS.md). For a large molecule,
`--resp-density 3` halves the time at that measured cost.

#### What is retired

`mdprep params --publish-residues` **deletes** the entries that have been
superseded by another one for the same residue at a more precise level, and
notes it in `index.json → superseded` with how to recover them. It is not
cosmetic tidying: with both coexisting, `param` would **never** choose the lower
one, so it only serves to confuse whoever looks at the folder. And the real
fallback is not that file, it is the **recipe**: a residue with no RESP set gets
AM1-BCC on the fly in seconds. `--keep-superseded` keeps both.

They are the same residue when unit, variant, charge, **connectivity
fingerprint**, protein force field and recipe version all match. The
connectivity matters: the two `FHI` are the same type of adduct but **not** the
same molecule (one bound through NE2 and the other through ND1), and they do not
supersede each other.

#### Declared limits

- **a single conformation**, the crystal's, and **a single orientation**. The
  Cornell protocol uses several of each so that the charges do not depend on
  one particular geometry;
- the CA comes out up to ~0.15 e away from what it would have in ff14SB: that is
  the price of fitting a single molecule against the simultaneous fit of the
  twenty amino acids that Cornell did. It is compensated inside the residue (the
  net charge is exact);
- **only the charges change**: the atom types and the bonded parameters
  still come from GAFF2 + `parmchk2`.

References: Bayly 1993 ([doi:10.1021/j100142a004](https://doi.org/10.1021/j100142a004)),
Cornell 1993 ([doi:10.1021/ja00074a030](https://doi.org/10.1021/ja00074a030)),
Singh & Kollman 1984 ([doi:10.1002/jcc.540050204](https://doi.org/10.1002/jcc.540050204)),
Psi4 ([doi:10.1063/5.0006002](https://doi.org/10.1063/5.0006002)).

### 5.19 RESP by default for ligand and cofactor (2026-09-28)

**Licences (the user's question).** Everything the RESP uses is free:
Psi4 is **LGPL-3.0** (conda-forge, no registration) and `respgen`/`resp` come in
**AmberTools** (open source, already a dependency). Nothing has to be downloaded
by hand: `mdprep install` creates the `mdprep-qm` env (unless `--no-qm`) and
`mdprep doctor` reports in one line whether the RESP is available. Gaussian is
out of the inventory of manual programs: it is no longer needed for anything.

**What changed.**

- `s06_param`: the ligand and the self-parameterised cofactor go through the
  same function (`_run_antechamber`; before, the ligand had its own copy of the
  recipe). antechamber still runs with ABCG2 — it gives the GAFF2 types and the
  fallback — and then `_aplicar_resp` replaces the charges; only then
  `parmchk2` and `tleap`.
- The fit of a ligand or a cofactor is the **standard RESP without
  restraints** (only the total charge): `resp.charges` no longer requires caps or
  a fixed backbone, and without them it passes neither `-a` to `respgen` nor
  `-q` to the 1st stage.
- **Keys**: the level goes in the key (`...-gaff2-resp` / `...-gaff2-abcg2`, and
  `-gfull`/`-ghonly` if the ESP geometry is not the input one). What was stored
  with AM1-BCC is still useful with `--am1bcc` and as the fallback without Psi4.
- **What is reused**: if there is stored RESP, it is used (even without Psi4).
  If there is only a fallback and Psi4 is there, RESP is computed (it is the
  requested default). If there is only a fallback and Psi4 is not there, the
  fallback is reused. If the RESP fails, it is stored with the key of the
  **real** level.
- `--modres-charges auto` also computes RESP when nothing is stored.
- `--am1bcc` goes back to AM1-BCC/ABCG2 in all three cases without asking about Psi4.
- `mdprep methods` declares the level **achieved** (not the requested one) with its citations.

**The worker's environment:** activating the `mdprep` env exports `PYTHONPATH`
to Python 3.12's `site-packages` (AmberTools does it), and the `mdprep-qm`
interpreter would inherit it and import a numpy of another version: everything
that launches Psi4 goes through `resp.qm_environment()`, which cleans it (F52). The
worker runs with `cwd` in the calculation folder.

**Measured on the GPU station (5G6R, Psi4 1.11, 22 threads, empty library):**

| molecule | atoms | charge | grid points | Psi4 | tleap |
|---|---|---|---|---|---|
| ligand (protonated β-carboline) | 24 | +1 | 16,379 | **20 s** | 0 errors |
| NADPH (`NDP`) | 74 | −4 | 44,066 | **12.5 min** | 0 errors |

The complete `param` stage took 17.6 min the first time; the second time it
comes out of the library in seconds.

**Validation against the published set.** Ryde publishes RESP/RHF/6-31G\*
charges for NADPH (`nadph-ryde`). Comparing by united atom (heavy + its H, 48
groups, so the names of the H do not matter):

| set | RMS vs Ryde | max | N1N (Ryde +0.229) | PN (Ryde +1.373) |
|---|---|---|---|---|
| **mdprep RESP** | **0.163 e** | 0.45 | +0.459 | +1.264 |
| mdprep ABCG2 | 0.248 e | 0.78 | **−0.552** | +1.604 |

The ABCG2 had the nicotinamide's N1N — the one next to the C4N that transfers
the hydride — with the **sign reversed**. What still differs in the RESP are
carbons of the riboses (C4B, O4B, C2B, C2D), buried atoms that the ESP of a
single conformation determines badly: it is the declared limit of one
conformation. **For NADPH the published set is still better** (`--cofactor
nadph-ryde`); our own RESP is for what has no published set.

**Acceptance tests**: they pin `--am1bcc`, just as they already pinned the force
field: their reference numbers were measured with AM1-BCC.

**Ligand geometry.** The input one (RDKit ETKDG + MMFF), not optimised.
It is the same decision as for cofactor and residues (F44 and the measurement of
ACE-ALA-NME): optimising in vacuum at HF folds flexible or charged molecules
into intramolecular H bonds. `--resp-geometry full` is still available.

### 5.20 Bonded metal sites (2026-09-30)

`metalsites.py` + `cofactors/published/metal/`. If a metal of the crystal matches
one of the seven parameter packages that ship, it is built with the **bonded**
model. They are not all of the same kind, and `cofactors/published/metal/README.md`
says which one each package is and where its files come from:

- **three of them taken from outside** and redistributed here: [Fe4S4(SCys)4]²⁻
  (Carvalho & Swart 2014), tetracoordinate Zn (ZAFF, centres 1–10) and, since
  2026-11-12, the P450 heme b with an axial Cys (§5.27). The first two have a
  parameters paper of their own; the heme does not: it is the model of the
  official MCPB.py tutorial (4ZF6);
- **four derived here with MCPB.py + Psi4** (F260, harvested 2026-11-23/24):
  the [Fe2S2] and [Fe3S4] clusters with their Cys, oxidised and reduced (§5.33).
  They are not published parameters; the methods paragraph describes them as
  derived with MCPB.py + Psi4, not as literature parameters.

The tree where they live is still called `published/` for historical reasons.
What each stage does:

- `separate` detects the site and chooses the centre (`metal_sites.json`).
- `protonate` fixes the state of the coordinating residues, gives them back the
  geometry of the crystal (pdb2pqr rotates His rings) and renames them to the
  package's unit only in the heavy-atom PDB; the PDB with H used for docking is
  left with standard names.
- `recprep` puts the metal into the receptor.
- `assemble` puts it into the complex.
- `tleap` loads `addAtomTypes` + `.prep` + `.frcmod` and declares the bonds.
- `validate` checks that they are in the topology.

Flags: `--metal-sites auto|mcpb|off` (`mcpb` also builds with MCPB.py + Psi4
what has no package, §5.25), `--zn-water h2o|oh`, `--heme-state` (heme b, §5.27),
`--fes-state ox|red` (the [Fe2S2] and [Fe3S4] packages, §5.33). With `--keep-ions`,
the Zn goes through the non-bonded model.

The Fe4S4 and ZAFF packages were **corrected** with respect to what is
distributed (C/O of the carbonyl of the Fe4S4 Cys; ZAFF types that overwrote the LJ of every ff14SB
carboxylate). The detail, the originals and the validation against the tutorial's
official prmtop are in `cofactors/published/metal/README.md` and at the end of
`ANALISIS.md`.

### 5.22 GaMD reweighting in `analyze` (2026-09-30)

`analysis/gamd_rw.py` + `analyze --gamd` (+ `--gamd-temp`). Expansion in 2nd-order
cumulants per bin (Miao 2014, the PyReweighting approach).
- **Production:** from step `ntcmd + nteb`, which comes out of `state.json` or of
  `gamd.in`.
- **Pairing:** row *r* of a `.dat` is frame `start + r·stride`, which pmemd wrote
  at step `frame·ntwx`, and `gamd.log` carries the step of each line.
- **Outputs:** reweighted %NAC per pair and replica (bins anchored at the cutoff
  and at the angle, so that no bin is left split), its interval between replicas,
  1D PMF of the reactive distance and 2D PC1–PC2 PMF.
- **ΔV diagnostic**, with a warning if σ > 10 kT.

**One decision that was measured:** a bin with few frames takes the weight of the
nearest populated bin. The global mean weight mixes states with different boosts
and biased the minority population by 17 % (test with an analytical solution:
Gaussian ΔV, where the 2nd cumulant is exact). Verified with a real `gamd.log`
from pmemd (CPU, 1CRN). The `sander` of AmberTools 26 does **not** have complete
GaMD: it only accepts `igamd`/`ntave`.

### 5.23 Cross-docking (2026-09-30)

`crossdock.py` + `mdprep crossdock`.
- Superposition by Cα: Needleman–Wunsch alignment per chain and iterative Kabsch
  with pruning at 2 Å.
- Reference ligand: the one that falls inside the box; bond orders from the
  `_chem_comp_bond`, or `--cross-smiles`.
- Docking with the exact parameters of `dock_energies.json`.
- RMSD with symmetry and without superposing.
- Hit rate in pose 1 and in any pose.

Trypsin (3PTB against 1C5T, 1C5S, 1C5Q, 1G3B, 1GI1, 1BJU, 1F0T): **7/7 in pose
1**, with a superposition of 223/223 Cα despite the chymotrypsin numbering with
insertion codes.

### 5.24 Pool of proteins × substrates (2026-09-30)

`pool.py`, which is switched on from `batch` with `--proteins-dir` or
`--proteins-file` (the TSV accepts mdprep options per row, validated against the
parser). At the user's request: a pool of enzymes × a pool of substrates and
reverse docking.
- `separate`, `protonate` and `recprep` run once per protein, in `_proteina`;
  each pair copies that folder and continues from `ligprep`, with
  `--skip-existing` by hash and arguments (F7) and argument inheritance (F46).
- The protein's stages go through `_run_all` restricted to them (`stages=`), with
  the checks of the WHOLE plan (`checked_for=`): docking waters (F157),
  `--no-ligand`, `--smiles`, restraints, and the inheritance of `state.json` with
  `--from` (F376).
- Output: long matrix (`matriz.tsv`) and pivot (`MATRIZ.md`), with rank within
  each protein, z-score per protein and delta against `--control`. Vina's
  affinity is not compared between proteins, and that is written in the matrix.

Verified: 3 trypsins × 3 inhibitors.

### 5.25 MCPB.py ↔ Psi4 bridge (2026-09-30 / 2026-10-01)

`mcpb.py` (the mdprep side) + `mcpb_worker.py` (runs in the `mdprep-qm` env) +
`metal_mcpb.py` (the integration in `param`). MCPB.py (AmberTools) builds the
bonded model of any metal site, but it only asks Gaussian or GAMESS-US for the
QM. The bridge does it with Psi4 and writes **only** what MCPB reads: from the
`.fchk`, coordinates and `Cartesian Force Constants`; from the `.log`, the
centres and potentials of the Merz–Kollman ESP. Steps 2–4 of MCPB run untouched.

- **Partial Hessian:** Seminario only uses the 3×3 blocks of the metal and of its
  atoms within `cut_off`. Only those atoms are displaced (central differences of
  analytical gradients; Psi4 1.11 has no analytical B3LYP Hessian).
  1OKL: 36 gradients instead of 456. The active ones are taken over the input
  geometry **and** the optimised one: MCPB defines the bonds over the input one,
  and a ligand that the optimisation moves beyond `cut_off` was left with its
  block at zero and k = 0 (F83). After `-s 2`, a bond to the metal with k ≤ 0
  aborts (`revisar_constantes_metal`, also when reusing from the library).
  Before the gradients there is a reference SCF on the undisplaced geometry
  (`psi4/ref/`, with every core); each displacement starts from its orbitals
  with `guess read` and, if Psi4 falls back to SAD, the worker aborts. That way
  they all stay in the same electronic state and the SCF takes far less time
  (F131). The reference is reused when resuming if the model did not change; its
  E, iterations and ⟨S²⟩ go to the log.
  With an open shell (UKS/UHF), the reference and the SCF of the large model's
  ESP carry Psi4's `stability_analysis check` and abort on a negative eigenvalue
  (Psi4's criterion); it is UHF→UHF, it does not see other multiplicities nor
  does it guarantee the ground state (F132). The Davidson of that analysis is
  given `SOLVER_MAXITER` (Psi4 1.11 does not pass it and stops at 60;
  `--mcpb-stability-maxiter`, default Psi4's, 100) and prints its table of
  iterations in the `.out` (F296). The orbitals of the converged SCF are saved
  before the analysis (`ref_orbitales_sin_estabilidad.npy`); if the analysis does
  not finish, resuming with `--from param` starts the reference from them and not
  from SAD, and demands a limit higher than the one that failed (F295).
  The large model's ESP has the same net with its own orbitals
  (`esp/esp_orbitales_sin_estabilidad.npy`, F297); the broken-symmetry SCF of
  `_bs_guess` uses the same limit and its failure is reported, but it is redone
  when resuming (F297).
  If an SCF of the QM (optimisation, reference, displacement, ESP, the two SCFs
  of the BS guess) runs out of iterations, the worker retries it with a ladder of
  Psi4 aids, one per rung and with the same MAXITER (`_scf_with_aids`, F307):
  SOSCF with Psi4's defaults and 20 % damping (our own decision, with no source;
  the manual gives no value) from the orbitals of the last iteration, and level
  shift 5.0 / cutoff 1e−2 (the "reasonable" values of the Psi4 manual) from the
  original start, only if that start is SAD or the raw BS guess (from converged
  orbitals it would be inert and is skipped). The rescued state goes through the
  same checks (stability, spin signs, that it read the orbitals, the same
  thresholds); a rescued displacement additionally gets the stability analysis
  (open shell), the valence assignment of the Fe of the reference (BS) and the
  energy-gradient consistency of its ±h pair against the worst of the pairs
  without aid (it aborts if it exceeds it); a rescued optimisation turns the
  E(opt)–E(ref) comparison into a WARNING. Every rung goes to the
  `.stdout`, to the result (`ayudas_scf`) and to the log as a WARNING.
  `--mcpb-no-scf-aids` turns it off and `psi4_scf_options` (now also without
  `broken_symmetry`, F308) overrides its values. The options of the rungs go as
  locals of the SCF module: after a failed SCF, Psi4 1.11 leaves a local
  `GUESS SAD` that ignores the global `guess read` (F309).
- **Water ligand:** MCPB retypes its O (OW → Yn) and does not write `HW-Yn-HW`
  (TIP3P is rigid because of the HW–HW bond, which MCPB's mol2 does not carry).
  `completar_angulos_agua` re-runs pymsmt's `gene_by_QM_fitting_sem` with a
  pre.frcmod that asks for it (F80).
- `--mcpb-no-opt` is in `all`/`param`/`mcpb`; the QM takes `--mcpb-nucleos` >
  `--resp-cores` > all but two (F84).
- `--mcpb-fc empirical` runs `-s 2e` (MCPB's empirical ones); the water angle
  still comes out by Seminario and only that line is inserted. QM already done in
  the folder with the same inputs is not repeated (`qm_hecha.json`). Implicit
  solvent ruled out: Psi4 1.11 has no analytical gradients with PCM (it falls
  back to finite differences of the energy) and ddX only gives energies (F86).
- `--mcpb-water-angle {seminario,gaff2}` (F87): the `HW-Yn-HW` of the water
  ligand by Seminario or the `hw-ow-hw` of the env's `gaff2.dat`
  (`mcpb.hoh_gaff2`, with no numbers in the code). **The default follows the
  mode** (F87 amendment): `gaff2` with `--mcpb-fc empirical` **and**
  `--mcpb-no-opt`, where the Hessian would be of a non-stationary point and
  EZAFF does not ask for it; `seminario` with the optimised small model, where
  the Hessian really is of a stationary point and moreover includes the metal.
  With `empirical` + `gaff2`, `necesita_hessiano` is false: `-s 2e` does not read
  the fchk (`gene_by_empirical_way` uses the small.pdb), so the QM is only the
  ESP of the large model. The choice enters the exact key, `clave_quimica`,
  `state.json` (`meta.mcpb_sitio.angulo_agua`) and `methods`; the keys compare
  against the **literal** value `seminario`, not against the default, so absence
  == Seminario is still unambiguous and old entries are not invalidated. The QM
  fingerprint does **not** include whether the Hessian is needed: a folder with
  the Hessian and the ESP serves a run that only needs the ESP.
- In empirical mode, `--mcpb-reuse-similar` transfers **only the charges** and
  recomputes the bonded terms with the acceptor's geometry (F96): EZAFF's
  constants are `k(d)` over the site's distances, and `-s 1`/`-s 2e` do not use
  QM. With Seminario everything is transferred (the ZAFF paradigm).
  `revisar_tipos_transferidos` aborts if MCPB retypes differently (the charges go
  by type) and it warns how much the two first shells differ.
- **Two uses:** `mdprep mcpb --mcpb-input X.in` (hand-written input: hemes,
  clusters, a metal that coordinates the ligand) and `--metal-sites mcpb`
  (monoatomic metals with no package, inside `param`; `--mcpb-metals`,
  `--metal-charge`, `--metal-spin`). The result goes into the library under
  `metal_mcpb/<hash>`, with the recipe `mcpb-psi4-r1` in the key.
- MCPB redeclares the **peptide** bonds of the residues it renames (their mol2
  have no head/tail): they go to `enlaces.json` with type `mcpb`.
- MCPB 26 uses ff19SB + OPC by default; `metal_mcpb` sets its `force_field` and
  `water_model` to the system's.

**Validation against the official tutorial (1OKL), same geometry as Gaussian:**

| | Result |
|---|---|
| V1: Gaussian Hessian trimmed to the active atoms | frcmod **identical** to that of the full Hessian |
| V2: Psi4 Hessian | M–L bonds −0.3 to −4 %; angles +0.4 to +9 % (mean 4.7 %); identical equilibria |
| V3: Psi4 ESP on its own grid | RESP charges RMS 0.042 e (max.: buried S of the sulfonamide) |
| V3b: Psi4 ESP on Gaussian's 3540 points | RMS 0.0014 e; Zn +0.445 against +0.434 |

V3b shows that the bridge is equivalent and that the difference in V3 is the
grid. Psi4's angle constants come out systematically somewhat stiffer. An
end-to-end case: 5CPA (Zn with bidentate Glu, His69, His196 and one water), see
`ANALISIS.md`.

### 5.26 `mdprep gui` (2026-10-01)

At the user's request: a separate option for whoever does not want to type flags,
in the style of the Cognitio assistant but for **Linux**. The CLI does not change.
- **It builds itself from `build_parser()`.** It takes every option of every
  subcommand (the parser's groups are the sections and the subcommand's own
  options go to "Essentials"), so a new option in the CLI appears in the window
  on its own. A test demands that they are all there and with no duplicates.
- **Equivalence rule:** an option is passed only if its value differs from the
  one the window displayed. With nothing touched, the argv is the bare
  subcommand, and `--config`, the library and the F46 inheritance go on resolving
  as in the CLI. What is displayed is argparse's default or, if it is `None`, the
  one the help declares, but only when that is a valid value (`NO_PRECARGAR`
  excludes the ones that describe instead of giving a value).
- **Run** destroys the window, prints `$ mdprep ...` and calls `cli.main` in the
  same process.
- tkinter (already in the env, zero dependencies); on X11 the wheel arrives as
  `Button-4/5`. Without `DISPLAY` it aborts with exit 2 and explains `ssh -X`.

Verified on the GPU station with Xvfb (test env `guitest`, separate from `mdprep`):
driving the window by script, `all --to separate` on 1CRN gave a
`protein_raw.pdb` identical (md5) to that of the same command typed by hand.

**Audit (2026-10-13).**
- Pieces of the help were being preloaded as if they were values (`se`, `la`,
  `el`, `CPU` when the default is `auto`, `8` from "8 GB", `<output>/analysis`).
  Now a text is preloaded only if the help gives a one-word value.
- `_listas()`: the options that the parser leaves as text but which have known
  values come from a list **read from the code that validates them**
  (`WATER_MODELS`, the catalogue of reactions, the ions of `SOLVENTE_BULK`,
  the managers of `install`). Closed ones: only those values (read-only
  Combobox). Open ones: editable suggestions (`--engine`, `--charge`,
  `--protein-ff`, `--ntwprt`, `--analyses`...).
- `REGLAS` (dest → conditions with their reason): the options that do not apply
  with the others as they stand are left greyed out, with the reason in the
  help, and do NOT enter the argv. Each rule repeats what the stage does (cited
  in the code): `--no-cofactor` turns off the cofactor group; the effective box
  mode (`center_on or pocket/cofactor`, as in s01) decides center-xyz,
  center-residues, ligand-ref-resname, center-atom and the fpocket ones; also
  gamma-ln/thermostat, RESP/`--am1bcc`, salt/`--salt-mM 0`, `--use-pose`,
  library/`--no-param-cache`, and in `batch` `--smiles` and `--structure`.
- `DINAMICOS` (dest → default according to other options) + `sincronizar()`: the
  field is recomputed as long as it still holds the last default displayed and it
  does not enter the argv if it matches. seeds ← replicas (`_parse_seeds`), dt ←
  hmr (`DEFAULT_DT_PS`/`HMR_DT_PS`), select-by and center-on ← apo, box ←
  fpocket, exhaustiveness/poses/energy-range/dock-runs ← `PRESETS`, output ←
  batch. Before, with 5 replicas the window went on showing 3 seeds.
- `errores_cruzados()`: mandatory options left empty, contradictory or
  alternative pairs, `--from` after `--to`, center-on xyz/residues without its
  data, `--slurm-chain` without `--chunk-ns`.
- The obsolete ones (help with "(obsolete)", "(historical)" or "[old name") and
  the shortcuts of `REDUNDANTES` are not shown; the CLI still accepts them.
- A "several (.smi)..." button next to `--smiles`: it picks the file and switches
  to `batch` with what has already been changed. Dialogues with file types
  (`TIPOS_ARCHIVO`).
- Font: the first of `FAMILIAS` that exists (Calibri; Carlito on Linux).
- What has been changed is highlighted in blue and there is a counter.
Verified with Xvfb on the GPU station driving the window by script (lists, greyed-out
fields, the assembled command) and on Windows by building the real window without
showing it (seeds, dt, apo, command).

**Catching up with the batches of 2026-12-30 (F1010-F1017).** The flags appear on
their own (the window is generated from the parser); what does not is the
intelligence. Measured against the real parser: 55 of the 78 options of `analyze`
had no rule, and the three of `--gpu-screen` were offered in all 29 subcommands.
- `--gpu-batch-size` / `--gpu-mem-limit`: only in `batch` and with `--gpu-screen`
  on (nothing else reads them: `gpuscreen.plan`/`run` are called only by
  `batch_cmd`). `--gpu-screen`: only with the GPU engine and not with
  `--proteins-file`/`--proteins-dir` (F964). It is NOT greyed out by subcommand,
  because `s05_dock` reads it to accept the poses of a grouped pass (F960).
- **An option of `analyze` only applies if ITS analysis runs** (`s12_analyze`
  dispatches `_ana_<name>` by `cfg.analyses`). The list is parsed by the
  program's own code: the parse moved from `config._build_cfg` to
  `analysis.constants.parse_analyses` and both call it. Which analysis reads
  which option was read off the code; for the atom selections it is declared in
  the table itself, `masks.MaskOpt.analyses`.
- The per-algorithm clustering rules are **generated** from
  `clustering.OPTIONS[].algorithms` (the hand-written ones said the same thing,
  and nothing kept them that way), plus `--cluster-mass` ← `METRICS_WITH_MASS`
  and the three sieve ones ← there being a sieve.
- `gui.namespace()` + `gui.module_errors()`: the window hands what the fields
  have to the program's OWN validators (`clustering.build`, `solvent.build`,
  `imaging.build`, `masks.build`, `gpuscreen.check_flags`) and shows the first
  line of the message, so an abort appears before launching and not after the
  library has been prepared. Only three checks are restated, the ones that need
  the analyses or the topology: `--keep-water` with mmgbsa, `--nc-groups`
  without `--nc-distance`, `--stride` < 1.
- `analyze` declares six argument groups and the window uses a named group of
  the subcommand as a section: Essentials goes from 87 fields to 9.
- Six fields opened empty because their help writes the default in a form
  `default_from_help` cannot read ("'start' (default, ...)"): the value is now
  read from the module that applies it (`clustering.DEFAULT_METRIC`,
  `DEFAULT_LINKAGE`, `DEFAULT_ALGORITHM`, `FIT_MODES[0]`, `imaging.AUTO`,
  `config.DEFAULT_RMSD_REF`). Untouched they are still not passed.
- `gui._on(values, sub, dest)`: a rule asks whether what it hangs on APPLIES,
  not only whether it has a value, so `--extra-ref-mask` does not survive a
  greyed-out `--extra-ref`.
- Looked at and deliberately left free: `--autoimage-mode` and
  `--autoimage-moveanchor` do NOT depend on `--autoimage-anchor` (`imaging.line`
  emits them next to a bare `autoimage`).

### 5.27 Automatic bonded heme b (2026-11-12)

`metalsites.py` (detection) + `cofactors/published/metal/hemo-cys-4zf6/` +
`metal_mcpb.py` (the MCPB route). Scope of §13.1, starting with the hemes.
- **`--heme-state {fe3-hs,fe3-ls,fe2-hs,fe2-ls}`** (charge of the Fe and
  multiplicity 2S+1: 6, 2, 5, 1). Without it, a `HEM` aborts showing the axis it
  found; with `--ignore-het` it is discarded as before, with a warning. The
  crystal does not show the state: there is no default.
- **Axis:** Cys through SG, His through NE2 or ND1, Met through SD and water,
  with the first-shell cutoffs of the Fe (`generic_cutoff("FE")`: N/O 2.5 Å, S
  2.8 Å, Harding 2006, §5.8); it warns about what is left between the
  cutoff and MCPB's `cut_off` (2.8 Å, the tutorial's). Any heavy atom of a
  HETATM other than water within 2.8 Å of the Fe aborts (a CO or a CN⁻ bind
  through the C; scientific review of 2026-11-13), just like a Tyr or more than
  two axial ligands. For the pentacoordinate package, an N/O/S off the axis
  within 2.8 Å also aborts: the 2.5 Å cutoff is «an arbitrary definition» of
  Harding's own and does not decide by itself between penta- and
  hexacoordinate. The other hemes (`HEC`, `HEA`, `HEO`, `HDD`, `SRM`, `HEB`) are
  not built and the warning says why.
- **Package taken from outside** (`PUBLISHED_HEMES`, a historical name): only
  Cys + `fe3-hs`, the pentacoordinate P450, with the model of the official
  MCPB.py tutorial (4ZF6), which has no parameters paper of its own.
  Units `FE1`, `HM1` (the heme without the Fe, heavy atoms of the crystal; tleap
  adds the H) and `CM1` (with head and tail set in tleap: the `.mol2` does not
  carry them). The charge of the site is read from the `.mol2` (−2). It requires
  ff14SB and TIP3P (`separate` stops). The GAFF types of the heme were renamed so
  as to coexist with GAFF2 and the frcmod comes out of the official prmtop (F121,
  F122); the detail and the verification are in the package's README.
- **The rest with `--metal-sites mcpb`:** the Fe goes in as an ion, the porphyrin
  as an organic residue (`naa`). `param` adds its H with the `HM1` template
  (geometry only), builds `HEM.mol2`/`HEM.frcmod` with antechamber (GAFF2,
  AM1-BCC −4 at a single point, as in the tutorial) and writes the MCPB input
  with `frcmod_files` and `gaff 2` (F123). An axial water goes in as H₂O. A heme
  site is not transferable (`clave_quimica` returns None). A heme package and
  another MCPB site in the same system abort (the unit names would clash).
- `validate` aborts if a bond with H ends up outside `BONDS_INC_HYDROGEN`
  (F121), for any system.
- `validate` also aborts if an H has more than one bond outside a `WAT` with
  O/H1/H2 (F180): pmemd.cuda does not accept it in its hydrogen SHAKE. That is
  why the ZAFF waters (WT1-WT3) go without the original's `LOOP H1 H2`.

**Verified (the GPU station).**
- The package against the official prmtop of 4ZF6 (with GAFF2 loaded): bonds,
  angles, dihedrals, impropers of the site, charges and LJ identical; 30 C–H of
  the heme in `BONDS_INC_HYDROGEN` (`tools/heme_metal/`).
- **2CPP** (P450cam + camphor, `--heme-state fe3-hs`, n = 1): `separate` → `validate`
  OK (charge 0, 5 bonds of the Fe in the topology, no bond with H outside
  SHAKE). Minimisation of 2000 steps on CPU (sander, with no restraints):
  Fe–S 2.20 → 2.30 Å (r0 of the model 2.32), Fe–N 2.01–2.08 → 2.08–2.14 Å (r0
  2.07–2.11). The site does not fall apart.
- **1A6K** (aquometmyoglobin, His + H₂O, `fe3-hs`, `--metal-sites mcpb
  --mcpb-no-opt`, n = 1). It ran on the GPU station with code c02cd3e (F131 + F132),
  in `~/pruebas_mdprep/alcance131_hemos/w_1A6K/`. It is the **first heme through
  the MCPB route that reaches `validate`**.
  - Models: the small one has 91 atoms, charge −1 and is a sextet; the large one,
    105 (`SITE_small.pdb`, `SITE_large.pdb`, `psi4_mcpb.json`).
  - `w_1A6K_scf.log`: «Listo: 5 etapas (param .. validate) en 8 h 19 min» and `rc=0`.
    The QM took 498.8 min (UKS B3LYP/6-31G*, 12 cores).
  - `validate`: charge 0, 22171 atoms, and the 8 declared bonds are in the topology.
  - The 42 gradients of the Hessian converged from the orbitals of the reference,
    in 10-22 iterations (median 16). The stability analysis of the reference and
    of the ESP found no instability (eigenvalues 0.003662 and 0.003649). ⟨S²⟩ 8.90-8.91
    (expected 8.75). The detail is in F131 and F132.
  - Parameters of the site: MCPB's frcmod (`SITE_mcpbpy.frcmod`, Seminario, not optimised) has as
    r0 the distances of the crystal. Fe–NE2 2.136 Å (k 45.1), Fe–O of the water 2.128 Å
    (k 43.8), Fe–N of the heme 2.020-2.046 Å (k 59.3-73.6 kcal/mol·Å⁻²).
  - **Minimisation on CPU** (pmemd serial, 1 core,
    `~/pruebas_mdprep/alcance131_hemos/min_1A6K/`). The `mini1/2/3.in` that
    `md-inputs` writes were run: restraints of 25/15/5 kcal/mol·Å⁻² on `!:WAT,Na+,Cl-`,
    2500 steps each, with `-ref SYS.inpcrd`. Afterwards, a fourth identical
    minimisation but WITHOUT restraints, to test the site.
    - The energy went from −56767 kcal/mol (step 1 of mini1) to −88577 (end of mini3) and to
      −89369 (end of the free one).
    - Fe–ligand distances with cpptraj (`esfera.dat`), from the crystal (`1A6K.cif`) to the
      free minimisation: Fe–NE2(His93) 2.136 → 2.155 Å; Fe–O(HOH 1001) 2.128 → 1.989 Å;
      Fe–NA/NB/NC/ND 2.020/2.046/2.030/2.031 → 2.029/2.066/2.053/1.999 Å.
    - The site does not fall apart. What moves most is the Fe–O of the water (−0.14 Å), the
      softest bond of the model.
    - The total BOND rises from 397 to 6583 kcal/mol, but it is all water: TIP3P goes
      flexible when minimising without SHAKE. Measured with cpptraj's `energy`, the BOND of
      the water goes from 0.3 to 6499 and that of the solute drops from 397 to 84 kcal/mol.

**What comes next (not done):** a short MD of 1A6K to see whether the shell of the Fe
holds at 300 K; Fe2S2 and Fe3S4 (**they were not there**; since 2026-11-23 they go through §5.33, in broken symmetry) (the parameters of Carvalho and Swart
are only in the ACS supplementary; through MCPB they need a model with two or
three antiferromagnetically coupled Fe, which a single high-spin multiplicity
does not describe), heme c (**done on 2026-11-23**, §5.27 bis) and the ligands on the Fe.

### 5.27 bis Heme c through MCPB.py + Psi4 (2026-11-23)

`metalsites.py` (section «Heme c»: `heme_c_thioethers`, `heme_c_site`,
`mcpb_heme_c_site`) + `metal_mcpb.py` (`_heme_c_with_h`, `heme_c_finish`,
`_cyx_types`).
- **Why MCPB and not a package:** the bibliographic review of 2026-11-23 found
  no AMBER parameters for heme c that were complete, free **and** with a
  documented method (table «Heme sources» in
  `cofactors/published/metal/README.md`). The project authorised deriving them with
  the protocol of §5.25.
- **Detection:** `HEC` + `--heme-state` + `--metal-sites mcpb`. The two
  thioethers are read from the `_struct_conn` of the mmCIF
  (`modres.covalent_bonds`; the same rule as `covalent.py`: never from the
  geometry) and have to be CAB–SG and CAC–SG to two Cys; a Cys with insertion
  codes aborts (the `_struct_conn` does not carry them). The axis, the state and
  the ligands on the Fe follow the rules of heme b (`_heme_site`). Without
  `mcpb`, without a state or without `_struct_conn` it aborts, giving the ways
  out.
- **Partition:** the unit of the heme ends at CAB/CAC; the Cys are left
  **whole** in the chain (`protonate` forces them to CYX with the class `T` of
  the ligands, which is not a bond to the Fe) and the SG–CAB/CAC bonds are
  declared in tleap.
- **QM (current version, the afternoon of 2026-11-23):** the two Cys enter the
  models of MCPB as residues of the site (`additional_resids`): the small one
  carries their side chains with the CA as a methyl, the large one the stretch of
  chain up to the His. The heme is fitted **with the real thioethers**, as in the
  two published works that could be read: Henriques 2013 (Cys cut at the Cβ as a
  methyl, p. 7 of the manuscript) and Autenrieth 2004
  («ethylthioethermethyl» groups). MCPB gives the Cys a RESP charge and a unit of
  their own (`CX1`, `CX2`). For the starting AM1-BCC, antechamber receives the
  heme with a link H on CAB/CAC (1.09 Å, CT–H1 of `parm10.dat`); that H comes off
  before MCPB (`strip_link_h`: its charge to CAB/CAC, the H of CAB/CAC retyped
  `hc` → `h1`).
- **After MCPB (`heme_c_finish`):** the terms of the SG–CAB/CAC bond come out of
  `parmchk2 -a Y` on a fragment with the real types (the Cys with those of its
  unit, the CB is `2C`; the heme with those of MCPB's unit, two layers of
  neighbours), filtered with `modres_param.filter_frcmod`; the two bonds are
  declared.
- **Multiheme (`split_heme_c`, `clone_heme_c`):** if all the hemes c are
  equivalent (state of the Fe, axial ligands by role —the His that follows the
  Cys of CAC is «motif», the other «distal»—, the two thioethers, the same
  atoms), the QM is done for the first one and its parameters pass to the others,
  as with ZAFF: the units by role, the Fe and the heme with their heavy atoms of
  the crystal (tleap adds the H), and each bond translated by role or, if it goes
  to a neighbour in the chain, by its position. The ends take the FINAL unit (in
  2CTH His34 is the «motif» of one heme and the residue before His35 the
  «distal» of another). `param` prints the Fe–L distances of each heme against
  the computed one and `methods` declares the transfer. Non-equivalent ones: it
  aborts.
- **Limitations (`methods` states them):** the SG–CAB bond and its angles and
  dihedrals are GAFF2 analogies (`c3-ss`, `c3-c3-ss-c3`, `X-c3-ss-X`) with
  penalty 0, not a joint fit; with `--mcpb-no-opt` the r0 of the Fe are the
  distances of the crystal; the transfer between hemes is a transfer of
  parameters between sites with different geometries.

**First version, discarded the same day by the scientific review.** It imitated
the `HEH` of `conste.lib` (the unit of the heme with the CB and the SG of the
Cys, the Cys as backbone stubs `CYO`). Two BLOCKING failures: the ACE cap of
His18, built with Cys17 without its CB, came out with two H and the link H 0.45 Å
from its CH3 (large model of 142 atoms with 594 electrons declared a doublet),
and the `CYO.mol2` with coordinates at zero made tleap put the H and HA of the
stubs on top of N and CA (0.000 Å), something that `validate` did not see (F270).
The QM launched with that version was cut off at ~30 min.

**Second version (Cys as CYX of ff14SB, heme with ethyls in the QM), replaced the
same afternoon** on reading the supplementary material obtained for the project:
Henriques and Autenrieth include the S in the QM model. Discarded model: its
QM of 1HRC was cut off (`rc=143`) and leaves no numbers.

**Verified.**
- Tests: `tests/test_heme_c.py`, `tests/test_f270_collapsed_bonds.py`,
  `tests/test_f271_heme_c_dropped_chain.py`.
- **1HRC** (His18/Met80, `fe3-ls`), MCPB models with the Cys: small one 121
  atoms (491 electrons), large one 167 (711), charge −1, doublet; parity of a
  doublet and minimum distance 1.01 Å (N–H).
- **2CTH** (cytochrome c3 of *D. vulgaris* Hildenborough, chain A, four hemes c
  bis-His `fe3-ls`; chosen because it is the protein of Henriques 2013, the
  reference for charges): the four hemes are equivalent, the QM goes for the
  A109 and the other three receive its parameters.
- **Mechanics tests** (FAKE Hessian and ESP, only to exercise the code):
  1HRC `param → validate` rc = 0 (15 bonds between residues in the topology,
  Cys as `CX1`/`CX2`); 2CTH `separate → validate` rc = 0, 59 bonds, four
  heme units of 74 atoms, six bonds of the Fe in each one,
  `collapsed_bonds: []`. The charges of those tests are worth nothing.
- **The real QM ran** on the GPU station: 1HRC with the Cys in the QM; 2CTH
  ran after it and is not analysed in this section. 1HRC:
  B3LYP/6-31G\*, Psi4 1.11, small model 121 atoms (7
  active) with Hessian, large model 167, 73,567 ESP points, 1094.9 min; the
  pipeline completed as far as `validate`, the sum over the site units is
  exactly −1.00000 and the relative RMS of the ESP fit is 0.02753 / 0.04161.
- **Charge validation against the QM (1HRC, 2026-11-25; ANALISIS F399):**
  atom-by-atom RMS against Henriques 2013, Table 2, «RESP MC Fixed Opt»
  (`tools/heme_metal/compare_hemo_c_henriques.py`, n = 37 over the macrocycle,
  its methyls and the C of the thioethers; united atom): **RMS 0.306 e, signed
  mean −0.007 e**. For scale, Henriques's own schemes differ among themselves
  by 0.018-0.183 e (Table S2 of the supplement, oxidised state), so ours is
  larger than any of those; the comparison is **not even** (another molecular
  model, another axial ligand, another basis on the Fe), so it is an order of
  magnitude and not a criterion. The Fe itself is **not comparable**: theirs
  is an imposed Mulliken charge, not a fitted one (they say so in the paper).

### 5.27 ter Site parameters provided by the user: `--metal-site-params` (2026-11-23)

`metal_external.py` + `separate` (`_metal_sites`) + `metalsites.tleap_lines`
(package `externo`) + `methods`. Project decision: Shahrokh 2012 is used
outside the library (it is not free). A `site.json` declares units (`from`:
HETATM groups of the crystal; `residue`: protein residue replaced), charge of the
state, the GAFF of the types, extra types and bonds. Checks: heavy atoms
identical to those of the crystal, sum of charges = declared charge (an integer),
every type with an element, and no line of the user's `.frcmod` made only of
types of ff14SB. GAFF 1: types renamed as in 4ZF6 (skipping names already used)
and the `gaff.dat` lines of those types copied as they are, wildcards included.
The first version used `parmchk2 -s gaff -a Y` and the scientific review found it
invalid with the real files: it aborts with `fe`, adds 20 impropers and explicit
torsions that covered up DIOXY's `X-cg-cc-X`, overwrote ff14SB in the unit of the
Cys and did not rename the NONBON. With the current version, Shahrokh's DIOXY
heme (without Fe or O2) built with GAFF2 + renamed types is identical to the one
built with `leaprc.gaff` (76 bonds, 130 angles, 194 dihedral terms, 2
impropers, charges and LJ; 0 differences; `~/scratch_hemoc/equiv_g1/` on the GPU station). `detect` does not look at the groups it uses
(`exclude_keys`). `methods`: citation, «provided by the user, not distributed with
mdprep» and sha256. Verified with a synthetic fixture
(`tests/test_metal_external.py`, `test_f272_*`, `test_f273_*`). **End to
end with the real files** (reconstructed from the `.doc` only in a scratch of
the GPU station, `~/scratch_hemoc/shahrokh_e2e/`; never in the repo): **1DZ8**, the
complex with O₂ of P450cam (Schlichting et al., Science 287 (2000) 1615,
doi:10.1126/science.287.5458.1615), chosen because it is the
DIOXY state that those parameters model, chain A. Out came F272 (version of
`gaff.dat`) and F273 (bonds of the `.mol2` against the crystal; the `HEM.mol2` of
DIOXY carries `O2A`/`O1D` swapped). With the `gaff.dat` 1.4 and the names
corrected in the copy: `validate` OK (charge 0, 61706 atoms) and the site is
identical to the authors' (92 bonds, 169 angles, 272 dihedral terms, 2
impropers, 85 charges and LJ; 0 differences). The element of each atom is also
compared against the crystal, and `methods` says if a residue unit does not
carry the `CX` CA of ff14SB.

### 5.27 quater Reference heme in a multiheme: `--heme-reference` (2026-11-23)

`--heme-reference CHAIN:NUM` (stage `param`, in `STAGE_ARGS`): the heme c that
receives the QM; without it, the first in the order of the structure. It has to
be one of the detected hemes c and equivalent to the others (if not, it aborts as
before). `methods` says which one it was and who chose it. Tests in
`tests/test_heme_c.py`.

### 5.28 Native contacts in `analyze` (2026-11-16)

`--analyses natcontacts --nc-groups 'A[/B]' --nc-distance <Å> [--nc-resoffset N]`
(`analysis/calculations.py:_ana_natcontacts`, validation in
`analysis/config.py:_native_contacts`, summary in
`analysis/summary.py:_summarise_natcontacts`). It is cpptraj's `nativecontacts`
action over heavy atoms, with `byresidue`. The native ones are those of the
reference (`ref [ini]`, or `first` with `--ref first`). Q = native(t) / N, with
N = rows of `writecontacts`: there is one per native contact, including those
with Frac 0. On 1UBQ it was verified against the «Setup N native contacts» of the log.

Decisions, taken with the scientific review:

- Outside `all`, because there are no default groups.
- **Mandatory cutoff.** cpptraj's default (7.0 Å, from `help nativecontacts`)
  between heavy atoms counts trivial contacts and leaves Q close to 1. The
  criterion of Best, Hummer and Eaton 2013 (4.5 Å, |i−j| > 3) could not be
  verified in their appendix, so it is neither used as a default nor attributed
  to them.
- Without `--nc-resoffset` and with a single group, `analyze` warns that the
  sequence neighbours are included.
- With `--ref first` each replica has its own native set, so Q does not enter
  the convergence between replicas.
- `methods` describes pairs of heavy atoms, hard cutoff and the exclusion by
  sequence. The reference is decided with a boolean flag
  (`ref_primer_frame`).

### 5.29 Interchangeable docking engine: AutoDock-Vina-GPU 2.1 (2026-11-19)

**What changes.** The `dock` stage is no longer tied to Vina's Python API. The engine is
chosen with `--dock-engine` and implemented by `mdprep/dockengines.py`:

| engine | how it runs | status |
|---|---|---|
| `vina-cpu` (**default**) | `from vina import Vina`, in process | the usual one; **all the project's validation is done with it** |
| `vina-gpu` | binary `AutoDock-Vina-GPU-2-1` (DeltaGroupNJUPT, Apache-2.0), through `run_script` | optional; the validation has **not** been redone |

Both leave the same artefacts (`dock_out.pdbqt`, `dock_energies.json`), so `placepose`,
`assemble` and `methods` never find out which one ran. The effective engine, its
parameters and the **md5 of the binary** are left in `state.json`; `dock_engine` is in
`STAGE_ARGS["dock"]`, which means that changing engine forces the stage to be re-run and
is inherited on re-entry.

**`vina-gpu` is NOT the default, and the redone validation gives no reason to change it.**
The Astex redocking with a 25 Å box **was repeated with the GPU engine** (§12.22): over
the 71 common systems and in a paired way, CPU 60.6 % against GPU 53.5 % in top-1, with
**5 discordant pairs and the 5 of them in favour of CPU** (exact McNemar p = 0.062). It
does not reach significance —it is not demonstrated that GPU is worse— but there is
nothing to back equivalence either, and the sign is unanimous. The publishable presets
are still measured only with Vina CPU.

**`exhaustiveness` is not mapped, and the reason is in the upstream source.** In
`AutoDock-Vina-GPU-2.1/main/main.cpp` the console option is **commented out** (line 608)
and the variable stays at 1 (line 544), which is what is assigned to `par.num_tasks` (line
335). That is: in Vina CPU `exhaustiveness` is the number of independent Monte Carlo
searches; in Vina-GPU that number is 1 and the parallelism is given by the *docking lanes*
(`--thread`). The structural analogue is `--thread`, but there is **no numerical
equivalence** published or measured: the sweep on the lab server (thread 1000/2000/4000/8000
× search_depth 0/10/26/50/100, 3 repetitions per point) gives top-1 affinities between
−8.52 and −8.65 kcal/mol, all within the spread produced by changing the seed at one and
the same point (−8.605 ± 0.020, n = 12). Inventing a mapping would be inventing a number:
`--gpu-thread` and `--gpu-search-depth` are exposed with the defaults of the binary itself
and it **warns** if someone passed `--exhaustiveness` with this engine.

**Hard limits of the binary, all read from its source** (not estimated), which abort
**before** touching the GPU: box ≤ 30 Å per axis compiled as it comes (`-DSMALL_BOX` in
`OpenCL/inc/kernel2.h`; 70 Å with `-DLARGE_BOX`, which is declared with
`--gpu-box-limit`); `min_rmsd` fixed at 1.0 (main.cpp 332); grid fixed at 0.375 Å
(main.cpp 769); no `--scoring` (there is no vinardo), no `--max_evals`. `--thread` ≤ 10000
is a recommendation of the README and comes out as a WARNING, not as an error.

**Reproducibility.** `--seed` exists and determines the run, even though the upstream repo
does not document it: measured on the lab server (n = 12, same seed) **−8.628 ± 0.000 kcal/mol and
RMSD 0.000 ± 0.000 Å** between the top-1 poses. The project's fixed-seed invariant is met.

With one input (1OWE, 20 Å box, seed 42), the same source compiled on the GPU station (RTX 5080,
driver 595.71.05, `sm_120`) gave the `dock_out.pdbqt` md5-identical to that of the lab server (RTX
2080 SUPER, driver 550.163.01, `sm_75`), and so did the three runs of the `publication`
preset. It was not tried with other systems, other GPUs or other manufacturers:
portability in general is not measured. Unlike what was observed in F237 (DFR1, Vina CPU,
2 machines), with 1OWE the GPU engine gave identical output on the 2 GPUs tried. They are
different systems and different engines: it is not known whether the difference is the
engine's or the system's.

**One invocation per GPU at a time (F194).** Two invocations of the binary that start
together on the same GPU do not coexist: of k simultaneous ones exactly one survives and
the others die with `CL_OUT_OF_HOST_MEMORY` (the GPU station: 60 failures in 90 processes, with
exactly 1 survivor in each one of the 30 rounds with k = 2-4). A single process takes up
≈ 11.4 GB of the RTX 5080's 16, the same with `--thread` 2000 and 8000.

**mdprep enforces it by itself: one file lock per GPU (F292, 2026-11-23).** Every
invocation of the binary takes an exclusive `flock` on
`/tmp/mdprep-vinagpu-gpu<N>.lock` (`<N>` = first entry of `CUDA_VISIBLE_DEVICES`, or 0:
the binary always uses the first device, `lib/main_procedure_cl.cpp`).
`/tmp` and not a per-user folder, so that it is seen by the mdprep processes of **any**
user of the machine; the file is left `0666` and is opened without `O_CREAT` if it already
exists (`fs.protected_regular`). If it waits, it says so (INFO, with how long it waited).
Two variables: `MDPREP_GPU_LOCK_DIR` (clusters with a per-job `/tmp`) and
`MDPREP_GPU_LOCK_TIMEOUT`, by default **3600 s** —chosen, not measured: a guard
against a hung process, not scheduling; the longest invocation measured is 7.71 s—, which
on expiry aborts the stage with the path of the lock. Measured on the GPU station: 3 simultaneous
`mdprep dock` × 10 rounds → **0 failures out of 30** (without the lock, 20 out of 30), 60
md5-identical outputs between the sequential batch and the concurrent one, and the **same
total time** as the sequential one (53.9 against 53.4 s): the GPU was never shared, so
ordering the queue costs nothing. The retry of F194 is left for what the lock does not see
(the binary launched by hand, another program on the card); its pause happens with the
lock released.

**`mdprep doctor` checks the OpenCL of the binary (F290, F293).** With a binary
configured, it resolves with `ldd` which `libOpenCL` it is going to load in the current
environment, asks that loader how many platforms it sees, and if it sees none it warns
`[!!]` with the fix (the `ocl-icd-system` link of the conda env or `OCL_ICD_VENDORS`).
With no binary it says nothing. The tool table also finds the binary through
`MDPREP_VINA_GPU`, which is what the stage reads.

**Provenance of the three decimals (F193/F222): the upstream binary gives ONE.**
AutoDock-Vina-GPU 2.1 prints the `REMARK VINA RESULT` with `setprecision(1)`
(`main/main.cpp`, `vina_remark()`), against the three decimals of Vina CPU. **All** the
three-decimal affinities of this document (the one just above and the whole table of
§12.21) were measured on the lab server with a local copy of the source that has **a single change**
with respect to upstream: `main/main.cpp:142`, `setprecision(1)` → `setprecision(3)` inside
`vina_remark()` (it is the output format, not the calculation). The patch is **neither
distributed nor recommended**: touching the source of a third party in order to publish
numbers is a decision that nobody took. Consequence for whoever uses the binary just as
upstream compiles it: their affinities have one decimal, their `score_spread` can only
come out as 0.0 or 0.1 and the `CONVERGE` verdict against `SCORE_SPREAD_MAX = 0.5` is met
almost by construction; **they can neither reproduce nor measure any of the numbers
above** without making the same change in their copy of the source. mdprep warns about it
with a WARNING (`dockengines.affinity_decimals`), but it cannot recover what the engine
did not print.

**Findings that came out of this integration:** F193 (the affinity of the `REMARK` comes
with one decimal), F194 (`CL_OUT_OF_HOST_MEMORY`, declared limit of the external engine since
23/12: on 23/11 it was reproduced with simultaneous invocations on the same GPU; the per-GPU lock
of F292 and the bounded retry are what mdprep does about it, and the cause lives in the driver), F195 (the centre was being trimmed to 4
decimals, fixed) and, from the scientific review of the branch, F220 (methods attributed
the GPU run to Vina CPU), F221 (`exhaustiveness` persisted with the GPU engine) and F222
(the provenance of the 3-decimal patch, this paragraph). From the test on the GPU station of
23/11 there also came **F290** (the conda env leaves the binary without an OpenCL ICD),
**F291** (the per-run record of the data sheet was overwritten with the requested n) and
**F292** (the fixed pause of the retry synchronises the processes that clashed; closed
with the per-GPU lock) and **F293** (the `doctor` table did not see the binary configured
through `MDPREP_VINA_GPU`). See ANALISIS.md. The verification with real runs is in §12.

---

#### 5.29.1 Massive screening: one invocation per batch (`--gpu-screen`, 2026-12-30)

`molechestra batch --dock-engine vina-gpu` used to spend **one process of the binary per
ligand**, and each of those takes ~11 450 MiB of the card (F194), rebuilds the affinity
grids of the receptor and reloads the OpenCL context. The binary already accepts a whole
directory of ligands in a single invocation (`--ligand_directory` / `--output_directory`,
documented in the upstream README and announced by `main.cpp` as "Using virtual sreening
mode"), which amortises everything that is per RECEPTOR over the whole batch.

| flag | default | what it is |
|---|---|---|
| `--gpu-screen` | off (opt-in) | group the docking of a `batch` into invocations of several ligands |
| `--gpu-batch-size` | `gpuscreen.BATCH_SIZE_DEFAULT` (chosen, **not** measured) | ligands per invocation |
| `--gpu-mem-limit` | the `MemAvailable` of the machine | host memory budget, in MiB |

**Where it sits in the pipeline.** `batch` runs in three passes: `…→recprep` for every
substrate (the stage that writes `receptor.pdbqt`, which the grouped pass reads), then the
grouped docking (`molechestra/gpuscreen.py`), then `dock→…`. The grouped pass only
PRE-COMPUTES the pose files at the paths `s05_dock` will ask for, plus an index
(`dock_gpu_batch.json`); `dockengines.dock_one_gpu` takes them only if receptor, centre,
box, parameters, binary, compiled kernels, seed, **the ligand itself (md5) and the
composition of the batch** match, and only when the run asked for `--gpu-screen` and not
for `--force` (F960, F966). **Single source of truth is kept**: convergence, records and
`state.json` are still written by `s05_dock` (which now also records `batched` per run and
`runs_batched`). The ligands that cannot go into a grouped invocation (F931 limits, F233
rings, F9 box) are detected over the whole library in `gpuscreen.plan`, named, and left
out of the batch instead of ending the campaign (F962, F967).

**What it costs scientifically (F929, declared):** inside one invocation the ligands share
the random generator, so a batched pose is not bit-identical to that ligand docked alone
with the same seed. It is the same search with another draw, and the size of that draw was
measured **on one system and one ligand**: 1OWE, 22 heavy atoms, top-1 pose, changing only
the seed, n = 12, −8.605 ± 0.020 kcal/mol (F193, and the campaign file
`<lab-server>:~/vina_gpu_20261119/resultados/analisis_completo.txt`). Carrying that to a
library of ligands of up to 129 atoms is an **extrapolation**, which is measurement 4
below. Nor does the same batch composition guarantee the same result: the order the binary
reads the directory in is `directory_iterator`'s and the standard does not specify it. All
of that is why the flag is opt-in and the manifest of each batch is persisted.

**Pending measurement on a real GPU [HIPO].** Nothing of this was measured on a GPU: the
lab machines are running production MD. The plan, to be run when one frees up (it does not
need a long queue: ~1 h on one card):

1. **Speed-up.** One receptor (1OWE), N = 200 prepared ligands, same box and
   `--dock-preset screen`. (a) `molechestra batch … --dock-engine vina-gpu` without
   `--gpu-screen`; (b) the same with `--gpu-screen --gpu-batch-size 200`. Measure the wall
   time of the `dock` stage of each (`/usr/bin/time -v`). **No threshold is set in advance**:
   nobody has published a speed-up for `--ligand_directory` and inventing a number here
   would be inventing it twice (once as a criterion, once as a result). What is reported is
   the ratio with its n, next to what it is supposed to amortise (the OpenCL context and the
   grids of the receptor, which are per invocation): if the ratio is close to 1 the fixed
   cost is not what the reading of the source says it is, and §5.29.1 says so.
2. **Host memory per ligand (the number F930 lacks).** `--gpu-batch-size` 25, 50, 100, 200,
   400 with the same library, reading `Maximum resident set size` from `/usr/bin/time -v`
   for each invocation — which is the tool the code itself now uses to size the batch
   (F961). Fit peak = a + b·n; `b` is the MiB per ligand, and it is the number that replaces
   the chosen default with a measured one.
3. **GPU memory.** `nvidia-smi --query-gpu=memory.used --format=csv -l 1` during a batch of
   400: check that it stays flat (the per-ligand buffers are released in the loop) and
   around the ~11 450 MiB of F194. If it grows with n, the reading of the source is wrong
   and `--gpu-screen` has to cap the batch by VRAM as well.
4. **How much the batch moves the result (F929), which is the measurement that closes the
   extrapolation above.** 20 ligands docked (a) alone with seed 42 and (b) inside a batch of
   20 with the same seed, choosing them so that the SIZE range of the library is covered and
   not only small ligands. Report ΔE per ligand and the RMSD of the top-1 pose, and compare
   the distribution against the seed-to-seed spread of F193 and of the campaign file named
   above (±0.02 kcal/mol, RMSD 0.165 ± 0.092 Å, **n = 1 ligand**). Criterion: if the batch
   moves things more than changing the seed does, the reading of F929 is incomplete and it
   has to be said.
5. **A ligand that fails inside the batch.** Put a 140-atom ligand into the directory,
   bypassing the F931 check, and confirm that the invocation returns the other results and
   that molechestra reports exactly that one as missing.

### 5.30 Membrane systems: `--membrane` (2026-11-20)

First item of §13.1 closed. Until now mdprep solvated everything in a box of
water, which for a membrane protein is the wrong system.

**Division of labour.** `packmol-memgen` (ships with AmberTools) **packs**
—it orients the protein with MEMEMBED (since F745 mdprep orients it with PPM3 by default), builds the bilayer, the water and the counterions—, and the
`tleap` stage of mdprep **parameterises**. The topology is not built by
packmol-memgen even though it knows how to: it does not know the ligand's RESP
charges or the cofactor's `frcmod` files, so it is passed everything except
`--parametrize`.

**What is not a choice of ours.** Force field **Lipid21** (the one that
AMBER gives as recommended) and water **TIP3P**: Lipid21 was
parameterised and validated with TIP3P, and a different `--water` aborts instead
of being silently overridden (since F665, except with the opt-in
`--membrane-allow-unvalidated-water`, which declares it not validated). From the same paper come the **semi-isotropic
barostat `ntp=3`** (without it the box scales equally along the three axes and
the bilayer deforms) and the **Berendsen barostat as the default**, the other
way round from the rest of mdprep, because Monte Carlo depresses the area per
lipid by 3.78 Å² on average over the 20 lipids of its Table 1. Source: Dickson,
Walker & Gould, *JCTC* **2022**, 18, 1726-1736, doi 10.1021/acs.jctc.1c01217.

**Ions.** mdprep uses Joung-Cheatham. For an **entirely anionic** bilayer
the paper measured that this condenses the bilayer below the experiment and
recommends K⁺/Åqvist; mdprep **warns and does not change the model by itself**.
The warning does not fire if there is a zwitterionic phospholipid to buffer it,
because that case is also measured (1 µs of POPC and DMPC with 0.15 M NaCl and
JC reproduces the experimental area). **The warning is published (F393):**
`tleap` keeps it in `state.json` (`fully_anionic`) and `methods` declares it
naming the real salt (`salt_cation`/`salt_anion`, which are also the counterions
of the packing) and the scope of the paper's measurement — K⁺, Na⁺ or Ca²⁺
counterions with JC parameters —, so passing `--salt-cation K+` does not switch
it off: what is recommended is K⁺ with Åqvist/ff99 parameters, which mdprep does
not apply on its own.

**Salt (F569, 2026-12-08).** Same convention as in water: packmol-memgen places
only the counterions (without `--salt`, with `--salt_c/--salt_a`) and the
`tleap` stage adds N = round(salt_mM × waters / 55500) pairs onto waters of the
packing chosen with the seed of F111 (`membrane_salt`, which shares
`pick_salt_waters` with the water route). packmol-memgen's `--salt` counts
the counterions within the concentration (cation = C·V, anion = C·V − |Q|):
an anionic bilayer ended up with almost no background salt. See ANALISIS F569.

**Three things that were found out by running the binary, not by reading it:**

1. **Lipid21 is modular and the packed PDB does not say «POPC».** A POPC is
   written as **three** residues: head `PC` plus tails `PA` (palmitoyl) and
   `OL` (oleoyl). Measured on a real 1AFO bilayer: 238 `PC` + 238 `PA` +
   238 `OL` for 238 POPC. Searching for `POPC` in the output finds nothing, and
   a check written from memory would have given «0 lipids» on a perfect bilayer.
2. **There is no `CRYST1`.** The periodic box is read from `packmol.inp` (the
   union of its `inside box` regions), not from the coordinates: deducing it
   from the minima and the maxima would give a smaller box and the system would
   compress on starting.
3. **MEMEMBED in parallel crashes.** With `--cpus 4` it died with
   `BrokenProcessPool`; with one core the same run works. mdprep does not pass
   it `--cpus` (the binary's default is 1). Observed once, in AmberTools 26
   with packmol-memgen 2026.3.25.

**What mdprep checks before spending GPU.** That every lipid asked for exists
in *this* installation (the list comes from the binary, not from a copy of
ours); that the packed PDB really has lipids; that the phosphorus atoms form
**two separate bands** —the cut is made at the largest gap and not at the mean,
which always gives half and half— with at least 15 Å of separation (the
thinnest bilayer the paper validates, DLPG, has D_HH = 29.33 Å); that the two
monolayers do not come out uneven; and that **the solute still comes first and
in the same order** after packing, because the `bond mol.N` of the disulfide
bridges and of the covalent cofactor are counted from 1 over the complex and
with another order would point at the wrong residues.

**Verification status.** The end-to-end run was done on 2026-11-20 on
the GPU station (1AFO, transmembrane dimer of glycophorin A, + POPC). The eleven
stages ran; `tleap` built the topology with 230 POPC, **net charge exactly
0.0000**, a **rectangular** box (β = 90°) of 88.78 × 88.78 × 90.86 Å, NATOM
consistent between prmtop and inpcrd, and a bilayer of **115 + 115**
phospholipids with the monolayers 28.9 Å apart.

**And it found a P0 failure on the first attempt: F234.** `validate` aborted
with 39 pairs of overlapping atoms, **26 of them heavy–heavy** (two
phosphatidylcholine oxygens at 0.61 Å). The cause was in `packmol.log`: PACKMOL
had finished with `ENDED WITHOUT PERFECT PACKING`, wrote «the best solution
found» anyway, and mdprep took it as good because it looked at the PDB and not
at the tool's verdict. Fixed with `membrana.verificar_convergencia()`
and `--membrane-nloop`; the `validate` message, which blamed the protein and
pointed at `--on-gaps model`, now distinguishes overlaps between lipids. Detail
in ANALISIS.md.

**Green end to end (third run, 2026-11-20).** With
`--membrane-lip-offset 1.2`, `mdprep all` finished with **rc = 0** and the
eleven stages in `done` in 17 min 56 s:

| | |
|---|---|
| packing | worst contact between molecules **1.96 Å**, 39 pairs between 1.5 and 2.0 Å (the minimisation settles them), **zero** below 1.5 |
| bilayer | **115 + 115** phospholipids, monolayers **34.6 Å** apart (published D_HH of POPC: 38.5 Å) |
| topology | 230 POPC = 230 `PC` + 230 `PA` + 230 `OL`; 12,129 waters, 28 Na⁺, 32 Cl⁻ |
| box | **rectangular** (β = 90°), 111.8 × 111.4 × 95.6 Å; PACKMOL's region was 106.7 × 106.7 × 92.0 (5 %, within the tolerance of the check) |
| `validate` | **done**, net charge **0.0000** |
| `md-inputs` | **done**, and `eq1.in` and `md.in` carry **`ntp=3, barostat=1`**: the semi-isotropic Berendsen the paper prescribes. **Correction of 2026-12-06 (F483):** those `.in` files did NOT run: pmemd.cuda 26 rejects `ntp=3` without `csurften>0` («ERROR: ntp=3 may only be used with csurften>0!»). This run only got as far as the inputs and nobody executed them. Since F483 they also carry `csurften=3, gamma_ten=0.0, ninterface=2` (Amber 26 manual, §23.6.8) |

**Which lever helps when the packing fails** (measured on this same system,
worst intermolecular contact between heavy atoms):

| | worst contact | pairs < 1.5 Å |
|---|---|---|
| defaults | 0.607 Å | 26 |
| `--membrane-nloop 200` | the same, and oscillating | the same |
| `--membrane-dist 20` | worse | — |
| **`--membrane-lip-offset 1.2`** | **1.997 Å** | **0** |

`--membrane-lip-offset` is **not** set by default: it is measured on a single
system (1AFO + POPC) and it changes the starting density of the bilayer.
mdprep detects the bad packing and suggests it.

F498 (2026-12-06): 1.2 was not enough on 1AFO with `POPC:CHL1//POPC:POPE:POPS`
(8 pairs < 1.5 Å, the worst at 0.96 Å), and the message still recommended
`--membrane-lip-offset 1.2`. Now `membrane.lip_offset_advice` (shared by
`check_packing` and the `validate` hint) says the value used and, if it was
already ≥ 1.2, does not recommend it again nor invent a larger one as measured.
F497: any `--membrane-*` without `--membrane` aborts in the preflight
(`membrane.check_orphan_options`, after inheriting; the one that comes from
`state.json` is only warned about). The list comes from `state.MEMBRANE_OPTIONS`,
which also feeds `STAGE_ARGS['tleap']` (F499: `--membrane-count` was missing).
F565 (2026-12-08): with offset 1.0, neither `--membrane-pbc`, nor nloop 200, nor `--short_penalty` cleaned up the
asymmetric bilayer of 1AFO (26-86 pairs < 1.5 Å); 1.2 + nloop 200 did (and 1.5 + nloop 200, F512). The default stays at 1.0 and the message advises
`--membrane-lip-offset 1.2 --membrane-nloop 200` with that measurement, the dilution (F510) and the plateau check (F567).

**MD protocol for a membrane (2026-12-06, F510-F512, F520-F526).** The first e2e of an
asymmetric bilayer (§12.26) could not be equilibrated. Changes, only with `--membrane` (water
systems stay byte for byte the same):

- **Restraints:** mini1/mini2 restrain solute + lipids (the historical mask `!:WAT,<cat>,<an>`);
  from mini3 on, and in heat and in all the eq stages, the Lipid21 residues are excluded
  (`membrane.lipid_residues()` ∩ prmtop labels): `!:WAT,<cat>,<an>,CHL,OL,PA,PC,...`.
  Source: tutorial 38 (01/02 `:PROTEIN+LIPID`, 03/04 `:PROTEIN+LIGAND`/`:PROTEIN`, 06/07
  `restraintmask = ':PROTEIN'`); CHARMM-GUI restrains at most the P of the headgroups. **It departs** from
  Lipid21, Lipid14 and tutorial 16, which restrain the lipids in their 5 ps NVT + 100 ps NPT (pure
  bilayers already relaxed); see ANALISIS F511. A residue of the
  solute with a lipid name aborts. The `lipid_ext` ones (BETA) are not in `lipid21.lib` and
  stay restrained (a warning is issued).
- **Heating:** heat = 5 ps NVT from 0 to 100 K (`tempi=0`); eq1 carries a `TEMP0` ramp
  100 K → T over the first 100 ps (`nmropt=1`). Source: tutorial 38 06/07 and Lipid21 («Heating to
  100 K was performed in a 5 ps NVT simulation», 100 ps of NPT up to the temperature).
- **Barostat:** `taup = 1.0` ps in eq and md (previously 0.2 / 5.0; Amber 26 manual: «The recommended
  value is between 1.0 and 5.0 ps. Default value is 1.0»); `ntp=3, barostat=1, csurften=3,
  gamma_ten=0.0, ninterface=2` stay (F483).
- **`skinnb = 5`** in the `&ewald` of heat, eq, md and gamd (tutorial 38 in 06/07/08; tutorial 16
  «to avoid skinnb errors»). Lipid21 uses 3.0 in its `prod.in`, but on bilayers with 100 ns of
  equilibration; mdprep's production starts at 0.5 ns.
- **10 Å cutoff** in heat, eq, md and gamd (F525; previously 9 Å although this module said 10). Lipid21:
  «a real space cutoff of 10 Å; a long-range analytical dispersion correction was applied to the
  energy and pressure». The correction is `vdwmeth=1`, the engine's default (Amber 26 manual,
  `&ewald`). The minimisations stay at 9 Å (tutorial 38 does not set `cut` in its own).
- **Packing:** `--membrane-lip-offset` is no longer presented as a lever: it dilutes (packmol-memgen's
  code: the lipids come from `X_len*Y_len/APL` without the offset and the water goes into the
  un-enlarged box). F701: with `--membrane-count` (`--lipnum`) the box side is √(Σ N·APL) from
  `memgen.parm`, so scaling the counts by F² enlarges the box and does not compensate: the advice
  no longer proposes it. First `--membrane-nloop` and the new option **`--membrane-pbc`** (opt-in,
  `packmol-memgen --pbc`; incompatible with the offset). The nloop default stays at packmol-memgen's
  20 (F522: the «50» in PACKMOL's message is not what its code does).
- **Per-leaflet report (F524):** `tleap` and `validate` report the area per molecule of the upper
  and lower leaflet (by z) and the mismatch with the `APL_FF` of `memgen.parm`; with an asymmetric
  bilayer they warn, citing Doktorova and Weinstein 2018 and Park et al. 2015 (≤ 5 %). It never aborts.
  The first group of `//` is the **lower** leaflet (packmol-memgen's help); methods stopped
  calling them outer/inner (F526).

**Declared discrepancies with Lipid21** (closed mdprep defaults, not to be changed):
`gamma_ln = 2` ps⁻¹ (Lipid21: 1.0, paper and `prod.in`); 300 K (Lipid21: the temperature of its Table 1
per lipid, e.g. POPC 303, POPE 310, POPS 298 K); minimisation of 3 × 2500 cycles
(2000 SD + 500 CG) against Lipid21's 10,000 steps (5000 SD + 5000 CG) and tutorial 38's five stages of
10,000, which also recommends minimising on CPU (mdprep runs mini1 on CPU with
`--mini1-engine auto` and mini2/3 with the engine). The 0.5 ns equilibration is a pre-equilibration:
Lipid21 equilibrated 100 ns and tutorial 38 notes «> 50 ns» for the area per lipid.

**Bilayer equilibration and plateau check (2026-12-07, F565-F567).** Only with `--membrane`
(water systems stay byte for byte the same, verified against main):

- **Stage without restraints (F566):** after the last eq with restraints, `md-inputs` writes one
  more stage, `eq{N+1}.in`, of NPT **without restraints** (`ntr=0`) with the same barostat as the
  production (`ntp=3`, `csurften=3`, `taup=1.0`), `cut` 10 and `skinnb` 5. Duration:
  `--membrane-eq-ns` (default **5 ns**; source: Amber's tutorial 38, `08_npt_pbceq.in`, «completing
  5 ns of simulation in NPT»; the file is 2,440,000 steps × 2 fs = 4.88 ns and mdprep takes the 5 ns
  the text says). `0` omits it with a WARNING. Output every 20 ps. The stage enters the common mechanism of
  the eq stages: `__EQ_STAGES__`, its own `ig` seeds (`seeds.equil_seeds`), the `-ref` chain of F545 (with no
  effect under `ntr=0`), `eqN.tNN` stretches of F536, `--continue`, `sitecheck` and `state.json`
  (`membrane_eq_ps`, `membrane_eq_stage`, `membrane_eq_freq_ps`). `export` translates it (OpenMM: k = 0 +
  `sim.step`; GROMACS: `eqN.mdp` without `define`). Methods declares it citing tutorial 38 and LiveCoMS
  (Smith, Klauda and Sodt 2019, «100+ ns» for mixtures).
- **Plateau check in `analyze` (F567, `mdprep/analysis/bilayer.py`):** it reads `cell_lengths` from the
  .nc files (its own classic NetCDF reader, with no dependencies), counts lipids per leaflet in the restart
  (`P31` heads of the Lipid21 phospholipids and `O1` of the CHL, sign of z with respect to the centre of the
  bilayer with the minimum image) and analyses the xy area in two windows: the second half of the bilayer
  stage and the whole production. Criterion of LiveCoMS §3.3.2 («block averages and autocorrelation analysis»,
  citing Venable, Brown and Pastor 2015). **mdprep's own rule** (there is no published threshold):
  the difference between the halves of the series against its error with the statistical inefficiency
  g = 2τ_int (ACF of the detrended residuals, automatic Sokal window with c = 5); DRIFT if
  |d| > t·σ_d (t = max(2, Student's t at 95 % with 2·n_eff − 2 df)); PLATEAU if not and n_eff ≥ 10 per half;
  otherwise, UNDETERMINED. Rates measured with synthetic series in ANALISIS F567. Without a plateau: WARNING in
  the log and in `SUMMARY.md`; it never aborts. It writes `data/bilayer_area_<rep>_<stage>.dat`.
  F605: without an `md-inputs` record in the folder (a `continue --rst` segment, an export converted to .nc,
  trajectories from elsewhere) the bilayer is recognised in the prmtop with the `continue` rule (≥ 2 Lipid21
  codes, `membrane.is_bilayer`) and only the production is checked, with a note in the log and in the report; the
  `export` README of a bilayer says that the check is in `analyze`.
- **Packing (F565):** see ANALISIS F565 for the packmol-memgen variants measured with offset 1.0.

**Orchestrator robustness in membranes (2026-12-06, F535-F538).** Only with `--membrane`
(`MINI_CPU=0` and `BOX_RESTARTS=0` leave the behaviour of water systems unchanged):

- **Whole minimisation on CPU (F535):** mini1, mini2 and mini3 run with the CPU engine that
  `MINI1_ENGINE` resolves (serial `pmemd`, failing that `sander`); with neither, it aborts (exit 10) instead of
  falling back to the GPU. Source: tutorial 38 (equi_input), «all of which I personally run in CPUs,
  hopefully using the MPI implementation [...] pmemd.cuda>pmemd.MPI>pmemd>sander» (probability
  of failure, from highest to lowest). `pmemd.MPI` is not chosen on its own (it needs an MPI launcher).
- **Restart on box change (F536):** an eq stage that `pmemd.cuda` cuts off with «Periodic box
  dimensions have changed too much from their initial values» carries on from its last restart, in
  stretches `rep*/eqN.tNN.*`, up to `MEMBRANE_BOX_RESTARTS = 10` times per stage (only a cap for
  robustness, with no effect on the protocol). **[HIPO]:** the only REPRO of the cut-off (F511) was run with the
  F545 bug active; the confirmation is left to the e2e with F545.
  Source of the procedure: pmemd.cuda's own message («restart the calculation from the
  previous restart file [...] It may be necessary to repeat this restarting multiple times»,
  quoted in archive.ambermd.org/201612/0328.html). It is detected in the `.out` and in the engine's output
  (stdout+stderr, `eqN[.tNN].engine.log`); the step of the partial restart is the **time of the restart
  itself** (`restart.read`, ASCII or NetCDF) minus that of the starting coordinates: pmemd does not flush the
  `.out` (Amber 26 manual, `mdout_flush_interval` = 300 s), so the `.out` is only a lower bound
  and a consistency check; an unreadable time, a restart outside an `ntwr` write or behind the `.out`:
  exit 14. NaN or `*****` in the last print or in the restart = the system blew up: exit 16, with no
  restart. No restart is deleted. The partial restart is saved as
  `*.rst.partial` and `eqN.rst` only appears when the last stretch finishes normally at its
  `nstlim` (final averages + `Final Performance Info`). The `&wt` windows (the eq1 ramp) are
  shifted by the number of steps already done. Another failure is not retried; the production stretches do
  not restart on their own.
- **Seeds of the stretches (F537):** stretch *t* (≥ 2) of stage *n*:
  `ig = s_r + EQUIL_OFFSET + 1000·(t−1) + n`, with the collision rule of `seeds.py`; the table goes
  into the script (`RESTART_SEEDS`) and into `state.json` (`restart_seeds`), and the production avoids it.
- **Reference of the restraints (F545, P0):** every stage with `ntr=1` (mini, heat, eq and each restart
  stretch) passes `-ref` = the same file as `-c` (`REF_PREV=1`). Source: tutorial 38 («-c $OLD -r
  $NEW.restrt -ref $OLD») and tutorial 16 («-c 02_Heat.rst ... -ref 02_Heat.rst»). Reason measured on
  the GPU station (1AFO, offset 1.5): the box goes from 135.8 × 135.5 × 94.2 to 126.8 × 126.5 × 79.4 Å in eq1, and eq2
  with `-ref SYS.inpcrd` gives RESTRAINT `*****` and TEMP NaN from step 250 on; with `-ref eq1.rst`, stable.
  Water: `-ref` = the initial inpcrd, unchanged. Consequence declared in `methods`: the displacement
  of the solute accumulated with respect to the initial pose is not bounded by the restraints, and a restart
  stretch is referenced to the partial restart of the previous one (the split stages are listed from
  `rep*/eqN.prov`). The records (`.prov`, `mini3.prov`) carry the `-ref` mode and the engines of the
  minimisation, only in membranes (the water ones stay the same): a stage run with the old reference
  or with another engine is not reused.
- **Record (F538):** the stage's `.prov` carries, after the F490 record, a line
  `stretch t ig=... start_step=... steps=... in=... out=... status=box-halt|complete` per stretch; the
  F490 comparison ignores those lines.
- **Orientation: two checks that only warn (F650/F651, 2026-12-10).** After packing,
  `membrane_orient.orientation_report` measures on `bilayer.pdb`, with the normal along z and the midplane at the
  midpoint of the mean planes of the phosphorus atoms of each leaflet (with no new number at all):
  (1) F651, heavy atoms of the solute in each leaflet (slice from the midplane → to the phosphorus plane); a warning if
  one leaflet is left empty or both are (criterion of ProPrep v1.23.0, `packmol_runner.py` `_LeafletVolumes`,
  applied to atoms instead of the MC volume of packmol-memgen's log); (2) F650, if the input is an entry
  of the PDB that OPM has, the angle between normals, the depth of the centre and whether it is flipped over with respect to OPM
  (procedure of ProPrep v1.23.0 `opm_check.py`, same public URL; the matching goes through
  `full.pdb` by coordinates identical to 3 decimals, and it does not require OPM's file to be an exact rigid
  copy: 1AFO's differs by 1.14 Å from model 1). **Alarm by angle (decision 2026-12-16):** WARNING
  if the normals differ by more than 5° and OPM puts the protein crossing its hydrophobic slab (atoms in the
  two boundary planes); 5° is the uncertainty of the tilt of a TM protein that OPM declares (Lomize et al.,
  NAR 2012, doi 10.1093/nar/gkr703), recorded in `defaults.py` (`opm_tilt_alarm_deg`). No alarm for
  peripheral ones (the same source: up to 50°) nor for the depth (there is no published bound for the centre). It warns «flipped over» with WARNING only in
  asymmetric bilayers (F526); in symmetric ones it is INFO. The URL/path and the SHA-256 of OPM's file are recorded. `--membrane-opm auto|off|ID|FILE`; it downloads once to
  `opm_<id>.pdb` in the work dir; with no network it is one log line. It goes to `stages.tleap.extra.orientation_check`.
  It is not in `STAGE_ARGS` (`state.MEMBRANE_REPORT_OPTIONS`): changing it does not repack.
- **PPM3 as the orientation method (F652, 2026-12-10).** `--membrane-orient {memembed,ppm3,preoriented}`
  (default `memembed` until 2026-12-17, today `ppm3`: see the F745 item below; `--membrane-preoriented` = `preoriented`; if it arrives together with another method, e.g.
  inherited from `state.json`, the explicit method wins with a WARNING).
  With `ppm3`, `membrane_orient.orient_with_ppm3` runs AmberTools 26's `immers` (the same PPM3 that ProPrep
  v1.22+ uses, the same input deck as packmol-memgen's `ppm3_align`) in `ppm3_orient/` with a persisted script, takes
  only the rigid transformation (Kabsch over the shared heavy atoms, RMSD ≤ 0.01 Å gate of ProPrep
  `orientation.py`) and applies it to the whole complex (`complex_tleap_ppm3.pdb`), which goes to packmol-memgen with
  `--preoriented`. `methods` cites PPM 3.0 (Lomize, Todd & Pogozheva 2022, doi 10.1002/pro.4219). In `tleap.extra`:
  `orientation_method` and `ppm3`. Validated on the GPU station with the real 1AFO (n = 1): 628 atoms moved with a fit RMSD of
  0.0005 Å; it ends up 10.9° from OPM with the centre at 0.1 Å (flipped over, with the N-terminus `in`), against MEMEMBED's 50.2°.
- **Side of the N-terminus (F730, 2026-12-16; project decision on option (b) of F650).** `--membrane-nter in|out`,
  **default `in`**: it is packmol-memgen's `--n_ter` (AmberTools 26 `main.py`, group `embedopt`: «By default proteins
  are oriented with the n_ter oriented 'in' (or 'down')», `self.n_ter = ["in"]*len(lipids)` if it is not passed) and it is what
  mdprep had been building all along. Recorded in `defaults.py` (`membrane_nter`) with that source. It reaches whichever method orients:
  packmol-memgen's orienter via `--n_ter` (in AT26 the default is `pymemembed`, its implementation in Python;
  the C++ MEMEMBED binary only with `--classic_memembed`, `main.py` line 178) and the PPM3 deck that mdprep writes; with
  `preoriented` it is not passed (nobody orients; if it was asked for anyway, WARNING) and it is left as `None`. In an asymmetric bilayer the leaflet
  at −z is the first group of `--membrane` (before the `//`, F526): with `in` the N-terminus looks at that leaflet. It is an option of arity 1 with `choices`, in `MEMBRANE_OPTIONS`
  (a stage arg of `tleap`: changing it repacks) and it is revalidated in the preflight because it can arrive from `state.json` or
  `--config` (F671). **A warning that changes nothing (reviewed 2026-12-16):** some OPM files declare the side in a
  `REMARK OPM <in|out> …`, with the same convention as the orienter (`pymemembed._get_nterm`: «'in' if N-terminus is
  inside (Z < 0), 'out' if outside (Z > 0)», which says it replicates MEMEMBED's `get_nterm()`; in OPM's files
  the first ATOM is at z < 0 in the `in` entries and at z > 0 in the `out` ones). Measured: six known entries with the
  line, `in` in 2KYH/3FB5/3F7Y and `out` in 1AFO/2KS1/3ODU, with the API's `topology_show_in` agreeing 6 out of 6; it is
  rare (4 out of 600 entries swept, 0.7 %) and the other two fields of the line are not interpreted. If the user did not
  ask for a side and OPM says the other one: **WARNING only in an asymmetric bilayer** (in a symmetric one it is INFO, because flipping the
  protein over is rotating the whole box by 180°: the same decision as F650 for «flipped over»); if they asked for it explicitly, INFO (the
  console wins, §2). The warning compares what was ASKED FOR, not the geometry achieved, which is judged by the F650 check. To
  `state.json`: `tleap.extra.n_ter` and, in `orientation_check.opm`, `n_ter`, `opm_n_ter` and `n_ter_matches_opm`;
  `methods` declares the option used (in `ppm3` and in `memembed`, naming `pymemembed`). OPM's API is not used
  (`topology_show_in`), which would give the side of any entry and not only of the 0.7 %: it is declared as what is missing,
  together with a real e2e with `out` (n = 0). (The API is used from F749 on, the next item.)
- **PPM3 is the default orientation (F745-F749, 2026-12-17; project decision on the benchmark of F745).**
  `defaults.py` registers `membrane_orient = "ppm3"` with its source (benchmark `tools/bench_orient/`: 33 transmembrane
  OPM entries crossing OPM's slab, random starting rotation; within 5° of OPM PPM3 30/33, pymemembed 11/33; beta
  barrels 8/8 against 0/8 (F746); pymemembed unseeded by packmol-memgen (F747)); `membrane_orient.ORIENT_DEFAULT`
  and the CLI help read it. `memembed` stays as an option; with it the log says that it is not seeded (F747,
  `method_notice`) and, if OPM's API classifies the entry as a beta barrel (`classtype_id` 2), a WARNING (F746).
  **Inheritance:** `--membrane-orient` was stored raw (None) when the default was used, so "None" no longer says what
  was used. `state.RESOLVED_IN_EXTRA` + `resolved_from_meta` read it from `stages.tleap.extra.orientation_method`
  (or `preoriented`/MEMEMBED for a bilayer older than F652), `pipeline.inherit_args` applies it (WARNING when it is
  MEMEMBED) unless the console set the method or `--membrane-preoriented`, and `State._previous_value` treats it as
  what was used, so inheriting it is not a change under `--skip-existing`. **F760:** the `tleap` preflight checks
  `immers` (`check_ppm3_available`) before packing. **F748:** PPM3 depends on the starting orientation in a minority
  of entries (5/36 moved > 5° between two starts, 8F6K by 66° with the lower energy far from OPM): declared in
  methods and MANUAL, no multi-start; the guard is F650's comparison with OPM. **F749:** OPM's API
  (`primary_structures?search=<id>`, `topology_show_in` + `topology_subunit`, cached as `opm_<id>_api.json`) gives
  the side of the N-terminus of one subunit; OPM's front end shows it as `membrane.topology_in`/`topology_out`
  ("N terminus cytoplasmic side"...), NAR 2012 defines topology as the "membrane side associated with protein
  N-terminus", and in the 33 benchmark entries with a subunit its first residue is at z < 0 in OPM's file exactly
  when the API says `in` (the `--n_ter` convention). API first, `REMARK OPM` as fallback; not compared when the
  topology subunit is not the first chain of the structure (where `--n_ter` acts). The default `--membrane-nter in`
  is never changed by OPM (reproducibility with and without network or after OPM changes, and the chain caveat):
  only advice. In an asymmetric bilayer `side_verified` False (no OPM entry, no network, `--membrane-opm off`, not
  comparable) is always a WARNING, and methods says it.
- **`--membrane-orient memembed` seeded by mdprep (F747/F811, 2026-12-17).** packmol-memgen 2026.3.25 cannot seed
  pymemembed (numpy's global RNG + numba's, no option; the C++ MEMEMBED uses `std::random_device`), and with
  `--membrane-ratio` the lipids per leaflet follow the orientation (F811, reproduced with 1AFO: 105:26//60:30:30 and
  107:27//61:30:30 from the same flags). `membrane_orient.orient_with_memembed` runs `memembed_worker.py` in
  packmol-memgen's interpreter (`shell.python_of`, the shebang; also used for pdb2pqr) with both generators seeded
  (`defaults.memembed_seed` = 42) and one thread, the same call packmol-memgen makes (`--keepligs`, `--mem_opt 3`,
  no `--barrel`), carries the rigid move to the whole complex (`_carry_rigid_move`, shared with PPM3, fit ≤ 0.01 Å)
  and packs it as pre-oriented. `state.json`: `tleap.extra.memembed` (seed, threads, energy, versions, fit); methods
  declares the seed, or the old "not seeded" sentence for a bilayer without that record. Reproducible on the same
  machine and software (tests in the AmberTools 26 environment); between machines not tested.

**Options taken from the comparison with ProPrep (2026-12-10, F665-F669, `docs/comparison_proprep.md`).**
- `--membrane-allow-unvalidated-water` (F665): with it, a `--water` other than TIP3P (only spce, tip4pew, opc, opc3,
  the ones in `s09_tleap.WATER_MODELS` with consistent ions) stops aborting and is declared as a NOT validated combination
  in the log, in `validation.json` and in methods. The default is still TIP3P. packmol-memgen's `--ffwat` acts only in its
  `--parametrize`, which is not used: the real water is placed by `tleap`.
- Lipid17 is not offered (F666): AT26 leaves it in `oldff/` and ambermd.org gives Lipid21 as the recommended one.
- `--membrane-dims X Y Z` (F667): packmol-memgen's fixed box (`--dims`); incompatible with `--membrane-dist`,
  `--membrane-dist-wat`, `--membrane-count` and `--membrane-lip-offset`; after `tleap` it aborts if box − extent
  of the solute < 10 Å (the cutoff of the membrane MD) along any axis (in xy, the extent is invariant under rotation about z).
- Found by the real build with OPC: F670 (`validate` took the EPW of the 4-site waters as a collapsed
  bond, in a water box too) and F671 (`--membrane-dims` did not survive inheritance from `state.json`).
  F672 (closed 2026-12-11): `validate`'s periodic image was measured on `complex.pdb`, which tleap and
  packmol-memgen rotate (in soluble systems as well); now it is measured on the inpcrd with the MD cutoff (10 Å in a
  membrane) and `methods` publishes only that measurement. F673: with `--membrane-dims` the packing advice names the
  measured composition, the non-reproducibility of offset 1.2 on 1AFO + POPC and `--membrane-pbc`.
- `--membrane-time-limit HOURS` (F668): a `timeout` around packmol-memgen.
- Stopped (F669): curvature, a double bilayer with a charge imbalance and solvent mixtures break the QC of two flat
  leaflets and the salt over water; the progress bar does not apply (log to a file).
- **PPM3's input uses the residue names of its library (F793, 2026-12-17).** `membrane_orient.write_ppm3_input`
  maps HID/HIE/HIP → HIS, CYX/CYM → CYS, ASH → ASP, GLH → GLU, LYN → LYS and the ZAFF units of a bonded Zn site to their parent in `ppm3_orient/ppm3in.pdb` only (the `RES`
  lines of AmberTools 26 `packmol_memgen/lib/ppm3/res.lib`); residues outside the library are logged and stored in
  `stages.tleap.extra.ppm3`. Benchmark through mdprep's real input (F820): PPM3 within 5° of OPM in 26/33 (median
  1.5°) against 30/33 (0.8°) on OPM's own atoms; still closer than pymemembed in 29/33 pairs.
- **pymemembed gets the same parent names (F910, 2026-12-26).** `orient_with_memembed` copied `complex_tleap.pdb`
  as is, and pymemembed (`packmol_memgen/lib/pymemembed/pdb.py`, `RESIDUE_MAP`) skips every residue outside the 20
  standard names, so the AMBER states and ZAFF units were out of its potential. It now writes `memembedin.pdb` with
  `write_parent_resname_input` (the F793 table, renamed `PARENT_RESNAME`); what was renamed and what is still
  outside the map go to the log and to `stages.tleap.extra.memembed` (`memembed_renamed`,
  `memembed_unknown_residues`).

### 5.31 User restraints: `--restraint` (2026-11-23)

Closes "custom restraints" of §13.1. Module `mdprep/restraints.py`; used by `md-inputs`.

**What it writes.** Amber NMR restraints: `nmropt=1` in the `&cntrl`, `&wt type='END'` and
the redirection lines `DISANG=restraints.disang` + `LISTOUT=POUT` right after the `&cntrl`
(in `heat.in`, after the `&wt TEMP0` lines of the ramp, which already used `nmropt=1`), and a file
`restraints.disang` with one `&rst iat=..., r1..r4, rk2, rk3` per restraint. Types: `dist` (2
atoms), `angle` (3), `torsion` (4). Source: Amber Reference Manual, "NMR refinement" / "The
&rst namelist"; the form of the energy was read from `disnrg`/`angnrg`/`tornrg` in
`pmemd/src/nmr_lib.F90` of Amber 26: linear below `r1`, `rk2 (r − r2)²` between `r1` and `r2`,
zero between `r2` and `r3`, `rk3 (r − r3)²` between `r3` and `r4`, linear above `r4`. **No
1/2 factor.** Units: Å and degrees; kcal/(mol Å²) and kcal/(mol rad²).

**Design decisions.**

- **No number by default.** The `&rst` initialises `r1`, `r4` and `rk2` at 0
  (`nmr_calls.F90`), which is not a physical default. If one of the six values is missing (or `k=` for
  `rk2 = rk3`), it aborts. There is no default for the stages either: `--restraint-stages` (`min`, `heat`,
  `eq`, `prod`, `all`) is mandatory, because restraining the production changes the ensemble.
- **Single-atom masks resolved against the real prmtop** (`ATOM_NAME`, `RESIDUE_LABEL`,
  `RESIDUE_POINTER`), in Python, without cpptraj: `:RESNUM@ATOM` (prmtop numbering),
  `:NAME@ATOM` (a single residue with that name) or `@ATOMNUM`. Ranges, lists, wildcards and
  distance selections are rejected **except** inside `com(...)` (groups, below). A non-existent
  residue, an ambiguous name or a missing atom abort listing what there is. What was resolved (the number and
  `RES N ATOM`) goes to the log, to the comment of the `.disang` and to `state.json`.
- **Groups / centre of mass: `com(MASK)`** (2026-11-26, F415). A position can be the centre
  of mass of a group, but **only if it is asked for explicitly**: a multi-atom mask without
  `com(...)` still aborts (and the message suggests the right form), so that a range written by
  mistake does not turn into a restraint nobody asked for. The spelling is Amber's own (the field
  `RESTRAINT` of the `&rst` writes `com(67, 68, 69)`) and it is not confused with an atom mask, which
  always begins with `:` or `@`. It is written as `iat(n) = -1` plus `igrN=` with absolute atom
  numbers (`iresid` is never written: it stays at its default 0); it works for the three types (`igr1..igr8`
  covers the 8 positions) and it mixes with single atoms. Three decisions with a source (Amber 26
  Reference Manual, 31.1, pp. 676-677): **an explicit `ir6=0` in every `&rst` with a group** (the default
  is sticky between namelists of the same DISANG, so an earlier `ir6=1` would carry over and the
  centre of mass would become an r⁻⁶ average; example 31.11.2 of the manual itself shows it:
  it puts `ir6=1` in the first `&rst` and omits it in the following ones), **every `igrN=` closed with a
  `0`** (as in the manual's example) and split over several lines if it is long, and **at most 200 atoms
  per group**, which is sander's limit: pmemd is more permissive, but `--mini1-engine auto` can
  run mini1 with sander (the same criterion as `MAX_RESTRAINTMASK`). A **full** group (200) does not
  carry the `0`: `igrN` is dimensioned `igrN(i), i=1..200` and there is no element 201 to put it in
  (F415 bis). The grammar accepted inside is `:RES[,RES...]` and/or `@ATOM[,ATOM...]` with numbers,
  ranges and names; wildcards and boolean operators are rejected with the reason. The initial value is
  measured with the **centre of mass** (`%FLAG MASS`), not with the centroid. Warnings (nothing silent):
  a residue name that matches several, a group that spans more than one molecule, a group wider than
  its own window, and the two unverified points. **Not verified:** (a) the GPU chapter
  (24.6.1) rules out `nmropt > 1` and allows `nmropt = 1` for whatever does not change the parameters of the
  force field, but says nothing about `igr`; (b) the sentence that enables groups in angles and
  torsions lists them beside two restraint types marked "sander only", so pmemd is not
  declared there either (a group in a distance *is* the worked example 31.11.5). mdprep did not
  run either of the two cases and `md-inputs` warns about both (ANALISIS F415).
- **`--hmr` and the groups.** The `.disang` does not change, but `--hmr` replaces the canonical prmtop with the
  repartitioned one, so the centre of mass of a group is computed with those masses: measured on the
  fixture's peptide, a whole residue shifts by 0.009-0.073 Å, the CA of the chain by 0.101 Å and a
  methyl by 0.146 Å with respect to the real masses. mdprep and the engine use the SAME prmtop, so they are
  consistent; what shifts is the reference the user may have measured in cpptraj/VMD.
- **Relative path** in `DISANG=`: the engine resolves it against the folder it runs in (the
  system's) and `run_replicas.sh` copies the `.disang` there. That way the `.in` files are valid on another machine and in the
  `bundle` deposit (an absolute path is not).
- **`--restraints-file`** JSON/YAML (a list of `{type, atoms, r1..r4, rk2, rk3 | k, label}`); it is
  saved in the work dir as `restraints_input.*` (the F219 pattern). An Amber `&rst` already built
  is **not** accepted: its `iat=` are atom numbers that cannot be checked against the intention.
- **Compatibility.** HMR and membrane (`ntp=3`): they do not touch internal-coordinate terms, no
  changes. Production: `md.in` with `iwrap=0` (F250). GaMD + restraints in `prod`: it aborts (it is not
  verified whether the restraint energy enters the potential that is accelerated, and
  `analyze --gamd` reweights with it); in `min`/`heat`/`eq` it is allowed. `export`: it aborts if there are
  restraints (the piecewise form with linear tails is not a standard term in OpenMM or in
  GROMACS, and no translation was written or verified).
- **Valid windows** (F251, F253): a wall of zero width is not allowed (`r3 = r4` with
  `rk3 > 0`, `r1 = r2` with `rk2 > 0`, except the lower side pinned at 0 of a distance or an angle: in
  `disnrg` the tail uses the slope at `r4`, which with `r4 = r3` is zero). In torsions, `r1` and `r4`
  no more than 180° from `(r2 + r3)/2`, because `tornrg` brings the angle to within ±180° of that centre.
- **One `.disang` per topology** (F252): the sha256 of the prmtop goes to the orchestrator, which aborts if the
  system's folder has another prmtop (`run --systems A B` with the same `.in` files).
- **Initial value**: each restraint is measured in the inpcrd (our own geometry in Python; it agrees with
  cpptraj to 1e-4 in the three types on the fixture), it is logged, stored as `initial` and, if
  it starts outside the window in stages with the positional ones (`ntr=1` on everything except the
  solvent), a warning says that the two pull against each other.
- `all` validates syntax, numbers, stages and the combination with GaMD **before** running the
  first stage; the masks, which need the prmtop, are resolved in `md-inputs`.
- `methods` describes them (es and en) with atoms, window, constants, units, stages and the
  convention without 1/2; `state.json` (`md-inputs.extra.restraints`) stores masks, `iat`,
  names, the six numbers, units and stages; `STAGE_ARGS` includes the three flags.

**Verification (the GPU station, 2026-11-23, n = 1 system).** Peptide ACE-SER-ALA-GLY-ALA-NME
(ff14SB, TIP3P), with one restraint of each type in all the stages, a shortened minimisation, heat
2 ps, eq 5 × 1 ps and production 2 stretches of 10 ps; scratch `~/scratch_restraints/`.

| | dist OG(2)–CB(5) | angle N–CA–C (3) | torsion φ (3) |
|---|---|---|---|
| initial value (cpptraj) | 10.6267 Å | 111.1001° | −179.9998° |
| energy expected by hand | 10 × (10.6267 − 3.5)² = 507.90 | 20 × (9.1001° in rad)² = 0.505 | 5 × (109.9998° in rad)² = 18.43 |
| `NMR restraints` of step 0 (sander and pmemd) | 507.904 | 0.505 | 18.429 |
| value at the end (cpptraj, sander) | 3.2617 Å (window 3.0-3.5) | 105.61° | −77.31° |

The energy of step 0 agrees with the form without 1/2 in the three types. They ran with sander
(all the stages), with pmemd on CPU (mini1) and with pmemd.cuda (mini2/3, heat, eq, md); in the
two chains the distance energy falls from 507.9 to ~0 during the equilibration and stays at
0.000-0.014 kcal/mol in the two production stretches. The first attempt with pmemd.cuda aborted
because of a small box (an 8 Å octahedron around the peptide: "run with -AllowSmallBox"), unrelated to the
restraints; it was repeated with a 16 Å box. **Careful:** the torsion window of that test
(`r1=-180 r4=160` around −65°) turned out to be invalid under F253 (unreachable upper wall); step
0 does not touch it because the initial angle falls between `r1` and `r2`. It was repeated with pmemd.cuda and
`r1=-200 r4=100` with the code already corrected (see below). The three restraints are intramolecular:
the test does not exercise the F250 case (wrapping between molecules), which is verified only in the
sources.

Tests: `tests/test_user_restraints.py` (fixture `tests/fixtures/restraints_peptide.prmtop`, the
same peptide in vacuum, out of tleap).

### 5.33 Bonded Fe2S2 and Fe3S4 clusters: `--fes-state` (2026-11-23, F260/F261)

**What is published is not enough** (full inventory in `cofactors/published/metal/README.md`):
Carvalho & Swart (doi:10.1021/ci400718m) give Kr and r_eq of the Fe–S bonds (SI, Table S1), the
types (Table 3) and the charge of each Fe (Table 2). There are no charges for the sulfides or for the Cys, no Kθ,
no dihedrals, no LJ. The Fe4S4 package we already use has all of that because Szaleniec completed it (its
angles of 7–18 kcal/mol/rad² do not come from the paper). The project authorised deriving the complete site with
our protocol.

**Derivation** (`tools/fes_mcpb/build_site.py` → `mdprep mcpb` → `make_package.py`):
- Clusters from high-resolution ferredoxins, NOT from the paper's crystal: in 1ZOY (2.4 Å) the
  clusters are distorted (Fe–S 1.88–2.37 Å, one Fe–Fe of 2.25 Å; measured) and the ESP of the large model
  is computed on the geometry of the crystal. FES from 1CZP A (1.17 Å; Cys 41/46/49/79) and F3S from 7FD1
  A (1.30 Å; Cys 8/16/49). MCPB.py with `cut_off 2.6` (it covers all the Fe–S/Fe–SG of those
  crystals; pymsmt never bonds metal to metal, `BIND_ATOMS`), ff14SB/TIP3P,
  B3LYP/6-31G\* (MCPB's level; the paper's OPBE/TZP+COSMO is from ADF, which is not free).
- **Broken symmetry (F260).** The states of Table 1 are antiferromagnetic and a low-multiplicity UKS
  from SAD does not find them. `mdprep/broken_symmetry.py` builds the guess: a high-spin SCF
  → corresponding orbitals (SVD of Cα_occᵀ S Cβ_occ) → the magnetic orbitals are
  rotated to end up localised on the Fe to be flipped (eigenvectors of its projection onto the
  basis functions of that Fe) → the n_flip = (n_mag − (mult − 1))/2 most localised ones go to β.
  It is asked for from the MCPB input with `broken_symmetry <mult alto espín> <Fe…>` (MCPB.py ignores
  the keys it does not know; measured in `MCPB.py`, the chain of `elif` has no `else`) and it reaches the
  optimisation, the reference of the Hessian and the ESP of the large model. `_bs_check` aborts if the
  SCF finishes with another pattern of spin signs; Psi4's stability is also asked for with
  multiplicity 1 (UKS). The BS SCF is converged **following the instability**: Psi4 1.11 does not accept `FOLLOW` with UKS, so
  the SCF runs with `CHECK` and `_following_instability` makes the stability routine see
  `FOLLOW` while it runs (the SCF loop already redoes the iterations after rotating). The [Fe2S2]⁺
  from the guess alone fell into a saddle point (eigenvalue −0.0196). `psi4_scf_options` (soscf,
  level_shift, damping…) is left for a BS that does not converge; since F307, if a BS SCF does not converge, the
  worker tries the ladder of aids on its own (SOSCF, damping, level shift) and `psi4_scf_options` overrides its
  values.
- States (`metalsites.FES_STATES`): [Fe2S2]²⁺ S=0 (BS from 11, flips Fe2), [Fe2S2]⁺ S=1/2
  (from 10, flips 4 e⁻ of Fe1, the one of Cys 41/46, which ends up Fe(II); up to F304 it said Fe2), [Fe3S4]⁺ S=5/2 (from 16, flips Fe1),
  [Fe3S4]⁰ S=2 (from 15, flips the Fe(III)). **A decision taken here that is still waiting for a project review:**
  for [Fe3S4]⁺ Table 1 gives S=3/2 at 0.00 and S=5/2 at 0.05 kcal/mol; I chose M_S=5/2 because with
  three high-spin Fe(III) d5 a determinant that flips whole ions can only give 5/2 or
  15/2: it is the usual BS for the experimental S=1/2 (which not even they find); the 3/2 is not built that way
  (an argument from the scientific review, which corrected my attribution to Table 2).
- All the Fe enter as MCPB's Fe³⁺ ion (IOD LJ of Fe³⁺/TIP3P): pymsmt's Fe²⁺ (`FE2`)
  does not work in AmberTools 26 (`write_gau_mkf`: "Could not find VDW parameters/radius for
  element Fe2"). The published Fe4S4 also uses a single LJ for its four Fe.
- Packages `fe2s2-{ox,red}-mcpb`, `fe3s4-{ox,red}-mcpb`: one unit per cluster (FSO/FSR/F3O/F3R)
  with the CCD names, Cys units CJ/CK/CV/CW, types J*/K*/V*/W* (none exists in
  AmberTools 26; Q and G do, in RNA.YIL/tumuc/toyrna). `metalsites._register_fes_packages` registers them
  only if they have `site.json`.

**Use:** `--fes-state ox|red` (without it, a FES/F3S aborts asking for it; with `--ignore-het` it is left
out with a warning). `separate` (`_fes_site` → `name_fes`) assigns Fe, S and Cys units **by the
environment of the protein** (F300, project decision): the Cys bonded to the cluster in sequence order
(or that of `--fes-cys CHAIN:NUM,...`, one per cluster) take the unit of the derivation's Cys in the
same position; each Fe, the Fe of the package whose Cys have those positions; the sulfides, by
bonds and, in the Fe2S2, by chirality with respect to the Fe and the 1st Cys. Another pattern or Cys from two
chains: it aborts asking for `--fes-cys`. Source of the criterion (the role of each Fe is set by the position of
its Cys): Dugad et al. 1990, doi:10.1021/bi00461a009; reading it as sequence order is our own
decision. Previously they were numbered by r₀ and it did not even reproduce the derivation's crystal.
- F304: the flipped Fe of the [Fe2S2]⁺ (the Fe(II)) is the one of Cys 41/46 of 1CZP → `flip (1,)` (Dugad
  et al. 1990). The QM of FES_red on the GPU station was built with `broken_symmetry 10 2`: rebuild the
  `SITE.in` before relaunching it.

**BS test (the GPU station, small model of [Fe2S2]²⁺ from 1ZOY, 10 threads):** high spin ⟨S²⟩ 30.03
(expected 30); BS converged in 19 iterations, ⟨S²⟩ 4.34, Mulliken spins +3.76/−3.51,
stable (minimum eigenvalue 0.043), 26.4 kcal/mol below the high spin (the paper, OPBE: S=5 at
17.35 kcal/mol from S=0, Table 1; same sign, another functional). **[Fe2S2]⁺ from 1CZP:** from the
guess, a saddle point (eigenvalue −0.0021); after one rotation, stable (+0.0015), spins Fe1
+3.88 / Fe2 −3.52 (Fe(III) d5 + Fe(II) d6: the flipped one with the smaller |ρ|, as in Table 2), ⟨S²⟩
4.48, 2.5 kcal/mol above the high spin (B3LYP; isoenergetic with OPBE in the paper).

**Status as of 23/11:** the complete derivation (`mdprep mcpb` of the 4 states, 10 cores) is running on
the GPU station (`~/scratch_fes/`, see STATUS.md); until it is harvested there are NO packages and `--fes-state`
stops, saying that the derivation is missing. The end-to-end test (1A70, 6FDR as far as `validate`)
is left for after the harvest (`~/scratch_fes/e2e.sh`).

**Harvest of the oxidised ones (23/11 at night):** FES_ox and F3S_ox finished with rc=0 and are in the repo
(`fe2s2-ox-mcpb`, `fe3s4-ox-mcpb`). BS kept in the three geometries (ESP: FES +3.91/−3.90;
F3S −3.78 the flipped one, +3.88/+3.86 the others; minimum stability 0.041–0.070). Against Table S1
all the r₀ come out longer (+0.02 to +0.16 Å); the worst is the Fe–μ3 S of the F3S (F299, open).
The numbering by r₀ does not reproduce the derivation's assignment even on its own crystal (F300,
open: `separate` warns about it). Spins and stability: `original/*_bs_guess.json` of each package.
The harvest found F298 (`NONB` not renamed, tleap without LJ). End to end for the oxidised ones:
6FDR and 1A70 (the latter with `--allow-bad-geometry` because of a D-Ala 1 from the deposit) reach `validate`.
Full table in the metal README. FES_red finished with rc=3 and F3S_red is still running: the
reduced ones are not harvested.

**Harvest of [Fe3S4]⁰ (24/11, branch `wt/f3sred`, F340/F341):** F3S_red finished with rc=0 (24/11
00:48, 406 min) and is in the repo (`fe3s4-red-mcpb`, unit F3R, Cys CW1–CW3, types W*). BS
kept in the three geometries: the flipped Fe (FE1, the one of Cys 49; which one is the Fe(III) is still
our own decision, F304) keeps the |ρ| of the oxidised one (−3.78/−3.94/−3.78) and the two Fe of the pair
drop by almost the same amount (ESP +3.68/+3.71 against +3.88/+3.86 in the oxidised one): the β electron stayed in the
pair, delocalised. Minimum stability 0.009–0.016, with no rotations. r₀ against 7FD1: up to +0.198 Å
(the Fe–SG of the pair, 2.43–2.44 Å); implicit Fe–Fe: the pair 2.695 Å, the other two +0.26/+0.30 Å above the same pairs of the crystal, as
in F310. The −3 model in vacuum has ~20 occupied orbitals above zero, HOMO +0.16 Ha (the ox one, 4, +0.025; F341, measured and closed: see below). Against Table 2 of the paper the trend of the spins agrees; the order of |ρ| lone/pair does not. End to end on
the lab server: 6FDR with `--fes-state red` reaches `validate` (tleap `Errors = 0`, 7 bonds, charge 0). Without
MD. fe2s2-red (FES_red, F301/F304) harvested on 24/11 at night, with the Fe(II) on FE1: F385.

**Sensitivity of the fe3s4-red charges to the continuum solvent (F341, the GPU station, 2026-12-06).** The
paper optimises with COSMO ε = 4.0 («a lower estimate for the value found in proteins», p. 614); the
package comes from an ESP in vacuum with 22/22 occupied orbitals above zero. Only the
ESP of the large model was redone with C-PCM of Psi4/PCMSolver, the same geometry, the same 42,824 points, the same
two-stage RESP of MCPB (`tools/fes_mcpb/f341_pcm_esp.py`, `run_f341_pcm.sh`, `f341_compare.py`;
the vacuum controls reproduce the ESP and `resp2.chg` exactly). With ε = 4: 0 occupied orbitals > 0
(HOMO −0.049/−0.039 Ha) and the BS intact. Against the package, the criterion of §12.24 **does not pass cleanly**.
The RMS per bonded atom gives 0.086 e (n = 19), but 0.0999 e (n = 13) without the N/CA fixed to ff14SB, and
0.120 e per free atom (n = 25). The sum over the whole cluster gives 0.067 e, but that of the Fe + its SG gives
+0.097 / −0.191 / −0.293 e. The Fe go from +0.63/+0.83/+0.87 to +0.73/+0.73/+0.71, with the order
inverted. **The package is not re-derived yet**: PCMSolver's cavity does not pass its own
checks (S not positive definite and 5 % deviation from Gauss's law, errors that the conda build
downgrades to a warning; with fine tesserae the deviation reaches 13 % and the SCF does not converge). It is left declared with
that uncertainty (±0.16 e per Fe, ±0.29 e in Fe + SG) and the re-derivation, conditioned in **F516**.
With water (ε 78.39, an upper bound) it moves further away (0.119 e). n = 1 geometry; fe2s2-red and the oxidised ones, not
measured. Detail: ANALISIS.md F341 («Closure») and F516.

Tests: `tests/test_fes_broken_symmetry_f260.py`, `tests/test_fes_sites_f260.py`,
`tests/test_f341_pcm_tools.py`.

---

### 5.34 Docking with flexible side chains: `--flex-residues` (2026-11-23)

**What it is.** Opt-in. `--flex-residues "A:45,B:23"` makes Vina sample those side chains together
with the ligand and makes the conformation of the chosen pose **reach the complex** that goes to MD. Without the
flag absolutely nothing changes: the receptor is still the rigid one from `obabel -xr`, which is the one
all the validation was measured with (Astex, top-1 58.1 %).

**Why it coexists with the rigid one instead of replacing it.** The rigid/flexible pair is written by Meeko
(`mk_prepare_receptor.py --read_pdb recN.pdb -o receptor_mk -p -f "A:45,B:23"`, meeko 0.7.1,
verified on the GPU station on 2026-11-23), which is not obabel: it perceives residues by templates and assigns
Gasteiger charges. That is, a flexible run differs from the default one in **two** things at once
—flexibility and preparation of the receptor— and its score **is not comparable** with the rigid ones. mdprep says
so (WARNING in `recprep` and in `dock`, `flex_residues` and `flex_receptor_tool` in
`dock_energies.json`) instead of letting it pass.

**Limit inherited from F102.** Meeko rejects the H of the cofactors (measured with NADPH and FAD), and
mdprep puts cofactor, metals and `--dock-waters` waters into the receptor. If Meeko cannot, the stage
**aborts with the reason and the outputs** (`--flex-templates` → `--add_templates`, or go back to the rigid one);
it never docks against a receptor that is missing the cofactor.

**Residues that cannot be flexible.** If the residue takes part in a bond that tleap declares
(`bonds.json`: disulfide, bonded metal, covalent cofactor) or coordinates a metal site of
`metal_sites.json` —**including the MCPB ones**, which by the time of `recprep` have not yet left
any bond in `bonds.json` because `param` writes them—, `recprep` **aborts** naming it. tleap builds those bonds on whatever
coordinates arrive: with the side chain turned the bond comes out stretched and nobody warns (F56 the other way round).
The docking does not know that the bond exists.

**How the conformation comes back.** Vina writes the flexible residues inside each MODEL between
`BEGIN_RES` and `END_RES` (a measured format, not an assumed one: see the verbatim output in
`tests/test_flex_residues.py`). `dock` splits the pdbqt: `dock_out.pdbqt` is left with the ligand only
—so `placepose`/meeko read exactly what they always did— and the side chains go to `flex_sidechains.json`,
one conformation per pose. `assemble` applies the one of the **chosen** pose when building `complex.pdb`. **The file
`protein_amber.pdb` is NOT touched**: it keeps the crystal rotamer, which is the one that
`placepose`, `crossdock` and `metal_mcpb` go on reading.

It works cleanly because the complex carries **heavy atoms only**: tleap rebuilds the H of the
moved side chain in its new geometry. Hard guards: if an atom of the side chain is missing in the protein, if the pose
returns **fewer** atoms than the side chain (half a moved side chain leaves stretched bonds that the
2.5 Å cutoff of `validate` does not see), or if an anchor atom (N/CA/C/O/CB) moved by more than 0.1 Å, the
stage **aborts**. The shortest contact of the moved side chain against the rest of the
protein is also measured: below 2.0 Å it aborts (except with `--allow-clashes`) and the `--keep-waters` waters that the
side chain displaced are removed like the ligand's (F58). Every displacement greater than 2.0 Å is warned about.

**Thresholds.** 0.1 Å is the round-trip error of the PDBQT (three decimals) with margin, not a physical
threshold; 2.0 Å is a **chosen** number (the order of the displacement a chi1 turn gives at CG) and
it only decides a WARNING. 2.0/2.4 Å are the `CLASH_HARD`/`CLASH_SOFT` that `assemble` already used.

**What is NOT reviewed: the protonation.** `pdb2pqr` chose the His tautomer (HID/HIE/HIP) and the
state of Cys/Tyr/Lys on the crystal rotamer, in `protonate`. Vina can turn chi2 of a
His (the ring is not symmetric: ND1 and CD2 swap places in a 180° turn) and `assemble` applies that
rotamer; tleap rebuilds the H by the **name** of the residue, so the system stays consistent,
but the choice of tautomer no longer corresponds to the hydrogen-bond network of the moved site and **nobody
re-evaluates it**. With flexible His/Asn/Gln/Cys it is worth looking at it by hand (or fixing the state with
`--res-state`).

**What it does not accept:** `--dock-engine vina-gpu` (the binary has no flexible-residues option).

**Verified end to end on the GPU station** (2026-11-23, 5G6R_apo, two flexible LEU 211,
`~/scratch_flexdock/run`): `recprep` → `dock` → `placepose` → `assemble` → `tleap`. The `complex.pdb`
carries the coordinates of the pose (CG/CD1/CD2 different from the crystal, N/CA/C/O and CB the same) and tleap
rebuilt 4343 H and generated prmtop+inpcrd.

### 5.35 Real multi-ligand: `--extra-ligand` (2026-11-23)

**What it is.** Opt-in and repeatable. `--extra-ligand "CCO:ETH"` docks another **different**
molecule at the same time as `--smiles`, in the same box: `Vina.set_ligand_from_file` of 1.2.7
accepts a list (verified on the GPU station on 2026-11-23). It is not `--n-lig-copies` (copies of the same
ligand, one per site, without docking) nor `pool`/`crossdock` (separate runs).

**The score is that of the SET.** Vina writes a single `REMARK VINA RESULT` per MODEL, which is the
affinity of the whole set; it does not decompose it per ligand and mdprep **does not invent** the
decomposition (`affinity_is_of_the_set` in `dock_energies.json`). Pose #k is pose #k **of the set**:
`placepose` picks one and every ligand travels in that same one. Choosing separately would build a
complex out of two different searches.

**Output format (measured).** Inside each MODEL the ligands go one after the other, in the order in
which they were passed, each with its `REMARK SMILES` and its ROOT/BRANCH tree, and each one ends in
its `TORSDOF n` line. The serials restart and all of them are UNL/1, so the **only** reliable
separator is that `TORSDOF` (`mdprep/multilig.py`).

**What each stage touches.** `ligprep` builds each SMILES with the same recipe (ETKDGv3 seed 42);
`param` parameterises each one with its formal charge, the same force field and the same charge
level as the main one; `dock` splits the output into `dock_out.pdbqt` (main) +
`dock_out_<RESNAME>.pdbqt`; `placepose` places each one in the **same** pose; `assemble` writes it
as a residue of its own (chain M, N…, resseq 851+); `tleap` loads its `.lib` and its `.frcmod`;
`validate` demands exactly 1 residue of each.

**`--extra-ligand` + `--flex-residues` abort together:** both split the same pdbqt and where the `BEGIN_RES` blocks fall relative to the second ligand was NOT measured.

**What it does not accept:** `--dock-engine vina-gpu` (the binary docks one at a time) and
`--n-lig-copies > 1` together with `--extra-ligand` (there is no measured way of saying where each
extra ligand goes in each equivalent site). Both abort with the reason.

**Scope completed on 2026-11-24 (F324-F328).**

- **`analyze`** knows the set: `TopoMap.extra_ligands` (declared by `--extra-ligand` or read from
  the `state.json` that `ligprep` left, never guessed from the prmtop). Each extra ligand has its
  own RMSD series (`ligando_<RESNAME>`, and `ligando_sitio_<RESNAME>` in the frame of the site) and
  its own clustering of binding modes; the **site** is detected around the whole set
  (`mask_ligand_set`), because the pocket houses them all. The reactive distance of an extra ligand
  is asked for with `--reactive-pair 'NDP@C4N:ETH@C1'` (it already worked: `_expand` resolves any
  resname of the prmtop). If a declared ligand is not in the prmtop, `analyze` aborts.
- **MM/GBSA: a declared decision, with no source.** With two molecules in the site nobody has
  published how to split the ΔG per ligand and mdprep does not invent it. `--mmgbsa-extra-ligand
  receptor` (the default) leaves the rest of the set on the **receptor** side: the analyte is still
  the molecule of `--smiles`, but that receptor is ANOTHER receptor and the number is **not** the ΔG
  of a run without the other ligand (the ligand-ligand interaction enters the ΔG and the
  desolvation is another one: measured, −3.1 against −10.2 kcal/mol in the same system). In that
  mode you have to look first at the RMSD of the extra ligand: it is part of the receptor, and if it
  leaves the site the receptor changes between frames and the ΔG mixes two states.
  `--mmgbsa-extra-ligand ligand` takes the **set** as the analyte: the ligand-ligand interaction
  cancels between complex and free ligand, and the ΔG is that of the set against the protein.
  Neither of the two is «the ΔG of the ligand in the presence of the other»: that would require
  separate trajectories or an alchemical scheme. The choice goes into `params.json` (it is a cache
  key) and into the log.
- **`md-inputs` did not need changes and is now tested:** the equilibration restraint is written by
  exclusion (`restraintmask='!:WAT,<cation>,<anion>'`, plus the O of the crystallographic waters
  since F383; function `restraint_mask`) and `ntwprt` cuts at the first solvent residue, so every
  ligand of the set ends up restrained and inside the trajectory. What was missing was the **F324**
  guard, which since **F366** also applies to the `--resname` of the main ligand (`ligprep` and
  `param` abort with a reserved name).
- **`--select-by distance`** can measure on a ligand of the set that is not the main one:
  `--extra-lig-reactive 'ETH@C1'` (repeatable). The distance per pose of each ligand that declares
  it is measured and recorded; if the main one does not declare `--lig-reactive` and exactly one of
  the extra ones does, **that** is the criterion (only with `--select-by distance`: by affinity
  nothing is measured). Given as an integer index it is rejected if the parameters of that ligand
  were reused from the library (the stored atom order is that of the entry, not that of this
  SMILES): there the name of the `.lib` goes. With more than one candidate it aborts: a criterion
  built out of two distances (the smaller one? the sum?) would be invented.
- **Parameter library:** it is used in the same way as for the main one. The key
  `RESNAME-InChIKey-charge-ff` already distinguishes two molecules (and two ligands of the same set
  cannot share a resname), so the old objection was not real.
- **`methods`** names the set: which molecules, their SMILES (species and protonation), their formal
  charge, their resname, that they were parameterised with the same recipe, and that the affinity
  reported is that of the set and is not decomposed.

**Which one is analysed, which one is left out, the two of them separately (2026-11-26, F420-F423).**
Up to here, with two ligands in the site, `analyze` **chose on its own**: `contacts`, `hbonds`, the
reactive distance and the MM/GBSA always measured the main ligand, silently, and a number of the set
was read as a number of the molecule. Now:

- **`--analyze-ligand RESNAME|each`** says which molecule of the set is the **analyte** of the
  measurements that measure ONE (`contacts`, `hbonds`, `dist`, `mmgbsa`). With `each` they are
  analysed **separately**: one series per ligand. The first keeps the names of a single-ligand run
  (`ligando`, `clust_lig.dat`, `hb_lig_don`, `mmgbsa/`) and the rest carry their resname
  (`ligando_ETH`, `rep1_contacts_res_ETH.dat`, `hb_lig_don_ETH`, `mmgbsa_ETH/`): an old run keeps
  the same masks, the same dataset names and the same output files (measured against d5e1457: only
  two comment lines change, which do not enter any fingerprint) and no series of the set can be
  confused with that of the main one (`TopoMap.series_tag`). The environment of contacts and
  hydrogen bonds is still **protein + cofactor**, as always: the other ligands are not added to it,
  so the **definition** is that of a single-ligand run. The **value** is not comparable with one:
  the other ligand occupies part of the site, so a drop can be occlusion and not a change of pose,
  and `analyze` says so in the log.
- **If nobody chooses and there is more than one ligand, it aborts** (`PreflightError`) listing the
  resnames and the three ways out (`--analyze-ligand <RN>`, `--analyze-ligand each`,
  `--exclude-ligand <RN>`). It is not interactive: «asking for the input» means stopping and saying
  what to pass on the console. The measurements that already give one series per ligand (`rmsd`,
  `rmsf`, `pca`, `cluster`) ask nothing, and neither does what has already named the residues:
  `--reactive-pair` writes the masks and `--mmgbsa-extra-ligand ligand` declares the analyte to be
  the set.
- **`--exclude-ligand RESNAME`** (repeatable, `analyze` only): that ligand is not what the run is
  about. It stops defining the site (`mask_ligand_set`) and cannot be an analyte (no contacts,
  hydrogen bonds, reactive distance or MM/GBSA of its own). **It is not deleted**: it is still in
  the prmtop, in the box, in the trajectory and — in the MM/GBSA — in the **receptor**, because it
  is physically there; **that is why it keeps its RMSD (`ligando_ETH`) and its clustering**. This
  last point is a correction from the scientific review of 2026-11-26: those are precisely the
  series that say whether it stayed where it was put, and the MM/GBSA warning sends you to look at
  them before citing that ΔG; deleting them left the number indefensible. It is a choice of
  **measurement and nothing else**: **it does not change the MD**. It is recorded in
  `meta.excluded_ligands` (F446, review of 2026-11-28): until the cut it travelled by **accident**
  inside `STAGE_ARGS["md-inputs"]`, and once it was taken out of there a later `analyze` measured
  something else without saying anything (another binding site and, with `--mmgbsa-extra-ligand
  ligand`, another analyte mask). It goes into `meta` and not into the `args` of a stage precisely
  so that re-deciding what is measured does **not** re-run `md-inputs`. It is written by **any**
  command that receives the flag on the console (`multilig.record_excluded`), not only the
  preparation: deciding what is measured **after** the MD is the natural case, and if the console
  won only for that run, two consecutive `analyze` runs over the same directory would measure
  differently depending on whether the flag was repeated. `--exclude-ligand none` is the escape
  —without it, a recorded choice could only be undone by editing `state.json` by hand, which is the
  coupling F446 came to break—. A recorded name that is no longer a ligand of the system does
  **not** abort (`analyze` does not die over history it did not write) but it is not silent either:
  it warns, because that filter also fires when the set is not declared, and then the run measures
  something else. `md-inputs` also **validates** the flag (`multilig.excluded`): a typo aborts in
  the preparation and not hours later, in `analyze`.
- **`--unrestrained-ligand RESNAME`** (repeatable, `md-inputs` only, **changes the physics**, F446):
  that ligand leaves the `restraintmask` (`!:WAT,<cation>,<anion>,ETH`), so during minimisation,
  heating and equilibration it **moves freely** while the rest of the solute is held (with the
  defaults, ~500 ps: 100 of heating plus the four equilibration stages with weight > 0). Both sides
  have to be said:
  - **the pocket does not relax with it.** The protein is held, so there is no induced fit: it is
    the docking's **rigid receptor** approximation stretched in time, not lifted. The induced
    relaxation still happens only in the last stage with `ntr=0`, which already existed.
  - **it can leave the site**, and nothing holds it back. What is **measured in this repo** is how
    far a free molecule travels with everything else held: in the 1CA2 control of F383 an
    unrestrained water went from **2.087 Å to 6.4 / 4.3 / 3.07 Å** from the Zn in the second
    equilibration stage, in **all three replicas**, with the solute still at 2 kcal/mol Å². Careful:
    that is **losing the coordination**, not leaving the site (at 3.07 Å the water keeps contacts),
    and besides, that case would **not** be measured by the check of §5.36 —a kept water is `WAT`,
    that is, solvent, never a ligand—. It is the reason to look, not an example of what the check
    catches (correction of F461).
  Looking at where it ended up is not trivial: `run_replicas.sh` runs mini → heat → eq → md
  **without stopping**, and the `ligando_<RESNAME>` series of `analyze` covers only the production,
  so the drift is seen with the **default** `--ref` (`mini3.rst`, previous to the heating) and
  **not** with `--ref first` (reference = first frame of production: a ligand that has already left
  looks stable). `analyze` warns about it by reading `extra.unrestrained_ligands`, and `methods`
  **declares** the exception in the Methods text (until the review of 2026-11-28 it said «with
  positional restraints on the solute» without an exception: the publishable text described a
  protocol that was not the one that ran).
  It frees **all** the copies of the resname (`ntr` is per mask) and does not touch
  `--restraint`/`--restraints-file`. The resname is checked against the `RESIDUE_LABEL` of the
  prmtop and it **aborts** if it does not exist (a mask that frees nothing with a log that says the
  opposite is worse than not having the flag; same criterion as F383). It is opt-in and noisy; the
  default does not change. The export to OpenMM/GROMACS follows the same mask
  (`restrained_atoms(free=...)`, and in GROMACS that moleculetype is skipped like the solvent).
  **Until 2026-11-27 this was done by `--exclude-ligand`**, the same measurement flag: a choice of
  analysis cannot change the ensemble that is sampled, so it was split in two (F446). The two flags
  are independent and combine: `--exclude-ligand ETH --unrestrained-ligand ETH` is what the old one
  did on its own. A run prepared before the cut stores `exclude_ligand` in the `md-inputs` entry of
  its `state.json`, where it meant both things: when that state is read **both halves** are migrated
  —the restraints to `unrestrained_ligand` and the measurement to `meta.excluded_ligands`
  (`state_keys.SPLIT_FLAGS` / `SPLIT_META`)—, so the re-entry writes the **same** `.in` files and
  `analyze` goes on measuring the same thing. A warning is given once, and nothing depends on
  anybody having read that warning (F447).
- **MM/GBSA per ligand.** With `each` there is **one run per analyte** (`mmgbsa/`, `mmgbsa_ETH/`),
  each one with the **other** ligands of the set in ITS receptor. They are the ΔG of two different
  analytes, **not** the two halves of one ΔG: the physics of each mode is the usual one
  (`mmgbsa_ligand_mask`, review of 2026-11-24, which is not touched). **Nor are they compared with
  each other**: each ΔG has ANOTHER receptor (the one that houses the other ligand), so their
  difference is not a selectivity and their order is not an affinity ranking. The analyte goes into
  `params.json` (it is a cache key; a cache written BEFORE that key existed is not recomputed for
  that alone, because the folder already fixes the analyte) and titles the table of the report.
  `--analyze-ligand each` + `--mmgbsa-extra-ligand ligand` **aborts**: they are different analytes
  and mdprep does not mix them.
- `summary.json` declares `topology.analytes` and `topology.excluded_ligands`, and `SUMMARY.md` puts
  them in the header: a number whose analyte the reader cannot know is not a result.
- **What is NOT verified yet:** none of these routes has run against real AmberTools. The
  end-to-end on the lab server that this section cites is from 2026-11-24, earlier than these flags. A short
  run is missing (1CRN + ethanol + isopropanol, 1 replica) with `--analyze-ligand each` —two
  `ante-MMPBSA.py` in two folders, with the known trap that they do not overwrite— and another with
  `--exclude-ligand`. Since F446 the run with `--unrestrained-ligand` is missing as well, which is
  the one that matters to look at: you have to see **where** that ligand **ended up** at the end of
  the equilibration, because nothing holds it.
- **CLOSED decision (project, 2026-11-28; it was the open one of review R2):** `run_replicas.sh`
  still does not stop between the equilibration and the production, and **it stays that way**
  —stopping would break the queues of chained runs—, but «look at where it ended up» no longer
  depends on somebody remembering: mdprep **measures it and marks it**. Comparing the `inpcrd`
  against `rep*/eqN.rst` is exactly what the check of **§5.36** does (F461), with a criterion of
  **contacts** (not a distance in Å, which would be a number without a source) and for **all** the
  ligands, not only the freed one.
- **Verified against AmberTools on 2026-11-28 (§12.24).** A real end-to-end run on the lab server on **7B7G**
  (BAZ2A bromodomain with the two co-bound fragments MS04 and B11, 105 residues, no metals): the 11
  stages, `validate` OK, MD of 2 ns × 1 replica and the three modes of `analyze`
  —the one that aborts without choosing an analyte, `--analyze-ligand each` (two `ante-MMPBSA.py`
  in two folders, without the trap that they do not overwrite showing up: the guard of `energy.py`
  was already there) and `--exclude-ligand`, which brought the site down from 24 to 16 residues and
  **took B11 out of the restraint** of the equilibration (the mask is NEGATED: `!:WAT,Na+,Cl-,B11`
  means that B11 is left **free**) keeping its RMSD and its clustering. There is still **no** real
  run of `--mmgbsa-extra-ligand ligand`, `--extra-lig-reactive` or sets of three or more ligands.

**Verified end to end on the lab server** (2026-11-24, `$MDPREP_VALIDATION_BASE/agentes/multilig/`): 1CRN apo + ethanol +
isopropanol (`--extra-ligand "CC(C)O:IPR"`), 1 replica of 20 ps, `all` → `run` → `analyze` in both
MM/GBSA modes. cpptraj accepted the new series (`ligando_IPR`, `ligando_sitio_IPR`,
`clust_lig_IPR`), the MM/GBSA cache was invalidated when the side changed, and `param --force`
reused the `IPR` of the library without running antechamber. Detail and numbers in ANALISIS.md
(section of 2026-11-24). `--extra-lig-reactive` (F328) was not exercised in a real run: it needs a
cofactor.

**Verified end to end on the GPU station** (2026-11-23, 5G6R_apo + ethanol,
`~/scratch_flexdock/multirun`): `ligprep` → `param` → `dock` → `placepose` → `assemble` → `tleap` →
`validate`. The prmtop has `LIG=1` and `ETH=1`. **F240**, **F241**, **F242** and **F243** came out
of there.

### 5.36 Was the ligand still in the site when the production started? `site-check` (2026-11-28, F461)

**What it solves.** The equilibration can take the ligand out of the pocket: it is what
`--unrestrained-ligand` (§5.35) makes possible. What is **measured** in this repo is how far a free
molecule travels with everything else held (the 1CA2 control of F383: a water went from 2.087 Å to
6.4 / 4.3 / 3.07 Å from the Zn in eq2, in 3/3 replicas, with the solute at 2 kcal/mol Å²). **That
case is not an example of what this check catches**: losing the coordination of a metal is not
leaving the site, and a kept water is `WAT`, which `multilig` **forbids** as a ligand resname (F366,
`resnames.RESERVED`) and which, even if it were forced, cpptraj leaves out of the `nativecontacts`
masks («Mask selection will not include solvent», measured: the mask selects nothing and the replica
comes back `not_checked`). Careful with the shortcut: `map_topology` compares `name == lig_resname`
**before** the solvent cut, so it is not the one that prevents it. It is the reason to look. **Of a
ligand that actually left during the equilibration there is still no measured case in this repo**,
and the check exists precisely so that, if it happens, nobody finds out too late. Since
`run_replicas.sh` runs mini → heat → eq → md without stopping and everything goes decoupled with
`nohup`, by the time somebody reads the warning the production **has already run**. Until F461
mdprep only asked you to «look at the last `rep*/eq*.rst`»: a control that depends on somebody
remembering.

**The three project decisions of 2026-11-28, taken:**

1. **It marks, it does not stop.** Stopping would break the queues of chained runs. The result has
   to end up recorded where it gets seen anyway.
2. **The criterion is one of CONTACTS**, not a distance in ångströms: a threshold in Å would be an
   invented number. Verbatim: «when it breaks 90 % of the contacts with the residues we take it to
   have separated», that is, **it is declared separated when it keeps ≤ 10 %**.
3. **It applies to EVERY ligand**, not only to the one that was asked for without restraints.

**What it compares.** The contacts of each ligand in the `*.inpcrd` (the starting geometry) against
those of the **last `.rst` of the equilibration** (`rep*/eqN.rst`, with N = the number of stages
`md-inputs` recorded in `extra.eq_stages`), which is the structure `md` starts from. One cpptraj run
per replica, on a single frame.

**What a contact is: the definition the project ALREADY has.** cpptraj's `nativecontacts` action
between heavy atoms (`!@H=`), `byresidue`, at the cut-off of `analysis/constants.py`
`LIG_CONTACT_DISTANCE` = **4.5 Å** —the same one the `contacts` analysis has always used— ligand
against protein + cofactor, with the native set taken from the reference (`ref [ini]` = the
`inpcrd`). Inventing a second cut-off would be inventing a second definition of contact. That 4.5 Å
**has no bibliographic source and none is attributed to it** (it is the project's own criterion, of
the same family as `SITE_RADIUS`).

**How far the argument of the ratio goes (scientific review, 2026-11-28).** That numerator and
denominator come out of the same `nativecontacts` with the same cut-off makes the verdict much more
stable than an absolute threshold in Å **while `retained` is in the middle**. In the regime in which
the check actually fires, **no**: because of the count by residues (below), with the N of a real
pocket `retained ≤ 0.10` amounts to «at most **one** residue», and there the cut-off **is** the
criterion. A concrete case: a ligand peeled off by one water layer, with all its heavy atoms between
4.6 and 5.5 Å, gives `left` at 4.5 Å and `in_site` at 5.0 Å. It is said that way in the MANUAL and
in the comment of `LIG_CONTACT_DISTANCE`; it is not claimed that the verdict is insensitive to the
cut-off.

**The environment is protein + cofactor**, the same as `contacts`. A crystal metal or het group that
is not part of a bonded model stays in `topo.others` and does **not** count as a contact, so an
inhibitor chelated to a non-bonded Zn can be marked `left` while being anchored. With MCPB/ZAFF the
metal goes in as a unit of the protein and it **does** count: the verdict depends on how the metal
was modelled.

**The «before» is the `inpcrd`, not `mini3.rst`.** It answers the question that matters («did it
stay where we put it?», that is, against the docked pose) and does not depend on the minimisation
protocol. It has a known bias, **towards `left`, not towards `in_site`**: the minimisation on its
own already breaks the marginal pairs (3.9-4.5 Å) and inflates the denominator. Measured in the
review of 2026-11-28 on a toy system (6×ALA + ALA, **free** minimisation of 1000 cycles, n=1,
pessimistic bound): `retained` = 0.50 without the ligand moving anywhere, losing the 2 residues that
had a single pair. With the N of a real pocket that leaves `retained` ~0.6-0.8, nowhere near 0.10:
**it does not generate false `left`s**. (`_ana_natcontacts` calls `mini3.rst` «the starting point of
the dynamics»; they are two different «befores» on purpose.)

**The only new number.** `site_contacts_retained_min` = **0.10**, in `mdprep/defaults.py` with
`flag=False` and its source written down: **project decision, 2026-11-28**, without a
bibliographic citation. Pinned in `tests/test_defaults.py` (`F461_VALUES`), as was done with
`parmchk2_penalty` in F454.

**The count.** Out of the `writecontacts` come the **native** atom pairs (including those with Frac
0: that is why their number is the N of the reference). On a single frame, Frac ∈ {0, 1}.
**Residues** are counted: a residue is still in contact if it keeps **at least one** atom pair.
`retained` = residues kept / residues at the start; verdict `left` if `retained <= 0.10`, `in_site`
otherwise, and `no_contacts` if the reference had no contact at all (there is no division by zero
and it is not called «it left»). The counts by atom pairs go into the result all the same, because
they are what cpptraj measured.

**One verdict per COPY.** With `--n-lig-copies` the mask of a resname covers **all** the copies, and
`--unrestrained-ligand` frees them all. Grouping their residues would let three copies that stayed
cover for one that left and the report would say «every ligand stayed». The grouping is by ligand
residue, each copy has its verdict and its row, and that of the resname is the **worst** of them
(finding of the review of 2026-11-28). Three details of the JSON with several copies: `retained` is
the **pooled** one (sum over copies) while `verdict` is that of the worst one, so a `left` with a
high `retained` is **not** a contradiction —you have to read `copies`—; `residues_kept`/
`residues_lost` are the lists of each copy **concatenated**, not a set (a residue can repeat, and
can be in both if one copy kept it and another lost it); and a copy **with no native contact at
all** does not appear in the `writecontacts`, so `retention` is given how many copies there are
(`copies_expected`) and declares the ones that were left unjudged (`copies_without_contacts`)
instead of letting them drop out of the report.

**«≤ 10 %» in practice is «almost nothing is left of it».** Residues are counted whole, so with a
small N the criterion is much stricter than it sounds: N < 10 ⇒ `left` means **zero** residues;
N = 10 ⇒ at most one. And N = 10 is not hypothetical: it is what `contacts` gave in the real 5G6R
run (`MD_50ns_analisis/data/rep1_contacts_res.dat` of that run, 10 pairs of residues). That
is: **there are almost no false positives**, and the dominant failure mode is the inverse one —a
ligand that slid into a neighbouring site and keeps 2-3 residues is reported `in_site`—. The MANUAL
says it in those words.

**Where the mark ends up (two places).**

- `site_check.json` **next to the run** (the same folder as the prmtop, the inpcrd and the `rep*/`),
  with the complete criterion, the global verdict, that of each replica and each ligand, and the
  `.rst` it was measured on. The `.in` and `.log` files of cpptraj stay in `site_check/`: the
  measurement is repeated by hand without going through mdprep.
- **At the very top of the report**: `analyze` runs the check **before** the analyses and
  `report._markdown` puts the «Ligand in the site at the end of the equilibration» block before any
  other section of `SUMMARY.md` (and therefore of the HTML, which is built from the same markdown).
  It also goes into `summary.json` under `site_check`, so that a script can read it.

**It always speaks.** If the ligand stayed, the report says so anyway (a check that only speaks when
there is a problem trains you to doubt whether it ran). If it could not be done —there is no
`*.inpcrd`, there is more than one, the `eqN.rst` is missing, cpptraj failed— the report says
**«could not be checked»** with the reason, replica by replica, and the global verdict is left as
`unknown`: it is never read as «it stayed». A `--no-ligand` system (F167) is another matter: it is
not a measurement that failed, so the status is `not_applicable` and the block says «does not apply»
instead of putting an alarm at the top of the report of a protein on its own (review of
2026-11-28).

**The `.rst` can be an intermediate one, and that is said.** `eq.in.tmpl` carries `ntwr=500`, so the
engine **rewrites** `eqN.rst` every 500 steps while the stage runs: that the file exists does NOT
mean that the stage finished. Each replica reports `equilibration_finished`, deduced from the only
signal that does not depend on parsing a log of the engine —that that replica has left some `md*`,
because `run_replicas.sh` runs heat → eq* → md inside one iteration per replica—. When it cannot be
confirmed, the JSON and the report say that it may be a snapshot halfway through the last stage,
instead of calling it «the structure the production starts from». That `md*` also has to be
**newer** than the `.rst`: with `--no-clean` the orchestrator does not delete `rep*/` and nothing
stops heat and the eq's from being run again, so the `md.out` of the previous run coexists with an
equilibration that is running now (second pass of the review of 2026-11-28).

**It never knocks the analysis over.** Any exception of the check comes back as `status:
not_checked` with its reason; `analyze` carries on.

**A subcommand of its own.** `mdprep site-check -o <system>` gives the same verdict **as soon as the
equilibration ends**, without waiting for the production: `_build_cfg(..., require_trajs=False)`
builds the same configuration as `analyze` but without demanding `rep*/md.nc`, so there is **a
single** way of reading a system. As the check is for every ligand, the question `analyze` refuses
to answer (`--analyze-ligand`, F420) is answered on its own instead of aborting.

**What it does NOT do.** It does not look at the production (a ligand can leave afterwards; that is
what `ligando_<RESNAME>`, `contacts` and the clustering are for), it does not touch
`run_replicas.sh` —the orchestrator still needs only bash + Amber— and it does not decide anything
about the MD (that changed on 2026-12-09 **only for the ligand of `--unrestrained-ligand`**: §5.37,
F595). Nor does it go into `methods`: that text describes the **protocol** that ran, and where the
ligand ended up is a QC result.

**Verification status.** The **syntax** of the `.in` is verified against real cpptraj (scientific
review of 2026-11-28; cpptraj **V7.6.2**, which is what printed the version — the «AmberTools 26»
comes from the name of the conda env, not from a version line): the exact text that
`sitecheck._script` produces was run, with `rc=0`, without Error or Warning, `Setup 23 native
contacts`. **Measured** there: `trajin` of an Amber `.rst` with `reference` of an `.inpcrd` works,
and the `eqN.rst` that **sander** wrote came out **NetCDF** (the templates do not fix `ntxo`) and
cpptraj autodetected it — that `pmemd.cuda`, which is what runs on the GPU station, does the same is
**inference** from the default of `ntxo`, not measurement—; `nativecontacts ... ref [ini]` with
`byresidue` reports `imaging is on` and works with a different box between `.rst` and `.inpcrd`
(tested by shrinking the box from 39.66 to 36.0 Å); two actions with different names coexist in the
same input; `writecontacts` **does** list the natives with `Frac 0` (the denominator depends on
that); it writes the pair **mask1 first**, that is, ligand before environment, which is what
`retention` assumes; and a mask that selects nothing gives `Error: Could not initialize action` with
`rc=1`. That `StageError` → `not_checked` comes out of that is **read from the code** (`set -euo
pipefail` of `shell.run_script` + `_check_cpptraj_log` + the `try/except` of `check`), not executed.
**It still has not been run on a real system prepared by mdprep**: the one in that verification is a
toy (6×ALA + a loose ALA, 3991 atoms, n=1).

**Tests:** `tests/test_f461_site_check.py`.

### 5.37 The gate before the production: `--unrestrained-ligand` stops the replica whose ligand left (2026-12-09, F595)

**What it solves.** §5.36 marks, it does not stop: by the time somebody reads the verdict, the
production has already run. With `--unrestrained-ligand` that stopped being hypothetical: in the
7B7G of §12.27 (c) the free B11 left **during the equilibration** in 1 of 3 replicas (0 of 3 in the
control with restraint), the check of F461 marked it, and the production of that replica ran all the
same. **Project decision of 2026-12-09: implement the gate.** It reverses decision 1 of §5.36 («it
marks, it does not stop») only for the ligand that was asked for free; for the rest of the ligands
§5.36 stays the same.

**What it does.** In the replica loop of `run_replicas.sh`, after the last `eq` (already renamed
from `.tmp` and with its `.prov` up to date) and before the production, the script calls
`python3 -c '... mdprep.sitecheck.gate_main'` with the prmtop, the inpcrd and `rep*/eqN.rst` (the
same pattern with which it already read the NetCDF restarts, F536: `sys.path` = `MDPREP_ROOT`,
cpptraj from the `PATH` chosen by `analysis.config._pick_cpptraj`, as in `analyze`). The gate has
**no criterion of its own**: it uses `_script` (the same cpptraj `.in`), `_run_cpptraj`,
`_read_replica` and `retention` of §5.36, with the same cut-off (`LIG_CONTACT_DISTANCE`) and the
same threshold (`site_contacts_retained_min`, read from `defaults.py` when measuring, not copied
into the script). It measures only the ligands of `--unrestrained-ligand`, against protein +
cofactor.

- If the ligand stayed (`in_site` in all of its copies): the production starts.
- If it left (`left` in some copy) **or if it could not be measured** (cpptraj failed, the resname
  is not in the prmtop, `python3` does not import mdprep): that replica does **not** run its
  production. A gate that could not measure is not a pass (§2: nothing silent).
- The other replicas carry on. At the end the script exits with **17** (codes 10-16 were already
  taken) and lists the stopped replicas; `mdprep run` translates it into an error that says so.
- The log says what was measured (residues in contact at the start and at the end, per copy), the
  value (`kept N %`), the threshold, its source and what to do. `rep*/site_gate.json` keeps the
  verdict with the sha256 of the `.rst` that was measured.

**Classifying the prmtop the same way as `analyze`, on a machine without `state.json`.** `md-inputs`
writes `site_gate.conf.json` next to the `.in` files with the ligands to follow and the names the
topology is classified with (`analysis.config.topology_names`, factored out of `_build_cfg` so that
there is a single way of reading them). The masks are computed when measuring, from the prmtop of
each system, so a `run_replicas.sh` run over several folders does not drag along residue numbers
belonging to another. The `MDPREP_ROOT` of the script now accepts the value from the environment,
for a machine where mdprep lives somewhere else.

**Resuming.** The gate measures **on every launch**, also when the `eq`s are skipped because of
`.prov`: a replica that was stopped is stopped again on the relaunch and never goes into production
silently. The only thing that is not measured is a production in chunks that has **already started**
(some `md.NNN.rst` on disk, run before F595 or with `SKIP_SITE_GATE=1`): the gate goes before the
production and cutting it in half would leave a replica of another length (scientific review of
2026-12-09); the log says so and F461 still marks it. With a single block (`NCHUNK=1`) `md` is
always re-run, so it is always measured. A copy without contacts in the `inpcrd`
(`copies_without_contacts`) stops it just like a failed measurement. Before measuring, the
`*_natives.dat` of the previous measurement are deleted: a cpptraj that writes nothing cannot return
yesterday's verdict. `mdprep continue` (F471) refuses a replica that the gate stopped, in its own
mode and by path (`--rst rep2/eq5.rst`), as long as the `.rst` that was measured is still the one on
disk; `--no-site-gate` lets it through, with a WARNING. And the later check of §5.36 recognises the
record of the gate: a stopped replica has no `md*`, and instead of «the equilibration may still be
running» it says that its production was not run.

**Skipping it on purpose.** `md-inputs --no-site-gate` (it goes into `STAGE_ARGS['md-inputs']`: it
changes the script) or `SKIP_SITE_GATE=1` in the environment, for one launch. Both leave a WARNING
at the top of the log and `decision: skipped` in each `rep*/site_gate.json`. Without
`--unrestrained-ligand` there is no gate (`SITE_GATE="none"`) and nothing changes.

**What it still does not do.** It does not look at the production (in the control of §12.27 (c) the
three replicas with restraint lost B11 **in production**: that is still said by `ligando_<RESNAME>`
and `contacts`). It does not decide what to do with a stopped replica: the log offers the ways out
and the decision is the user's.

**Tests:** `tests/test_f595_site_gate.py` (the bash ones run on Linux; on Windows `shutil.which`
does not find the fake cpptraj without an extension and they are skipped with the reason stated).

### 5.38 Choosing the clustering: the four cpptraj algorithms (2026-12-30, F940-F949)

**What there was.** `analyze --analyses cluster` emitted one hard-wired cpptraj line,
`rms nofit hieragglo clusters <N> averagelinkage sieve <N>`, and the console could only change the
two `<N>` (`--clusters`, `--sieve`). The algorithm, the linkage, the distance metric, how the sieved
frames are restored, which frame represents a cluster and which atoms are clustered were all
decisions taken inside the program and not reachable from outside.

**What there is.** `molechestra/analysis/clustering.py`: ONE table (`OPTIONS`) that declares, for every
option, its console flag, its cpptraj keyword and which algorithms accept it. The validation and the
rendering of the command both read that table, so the console and what cpptraj gets cannot drift
apart. `AnaCfg.cluster` holds the resolved configuration and is the authority; `AnaCfg.clusters` and
`AnaCfg.sieve` are kept in step with it in `__post_init__` so there is still one value for each.

- **Algorithms:** `hieragglo` (default, with `single`/`average`/`complete` linkage, `epsilon` or
  `clusters` as the stopping criterion, and `epsilonplot`), `kmeans` (`clusters`, `randompoint`,
  `kseed`, `maxit`), `dbscan` (`minpoints`, `epsilon`, `kdist`/`kfile`) and `dpeaks` (`epsilon`,
  `noise`, `dvdfile`, `choosepoints`, `distancecut`, `densitycut`, `runavg`, `deltafile`, `gauss`).
- **Metric:** `rms` (default), `srmsd`, `dme`, `qrmsd`, with `mass` and `nofit` emitted only for the
  metrics that document them.
- **Transversal:** `sieve` (with `random`, `sieveseed`, the restore method and `repsilon`),
  `bestrep`/`savenreps`, `pairwisecache`, and the diagnostics `sil`, `cpopvtime`, `avgout`.
- **Atoms:** the ligand is still its heavy atoms by default (`--cluster-include-h` adds the
  hydrogens, `--cluster-mask` writes the mask out) and the protein is still `@CA`
  (`--cluster-bb-mask ca|backbone|heavy|<mask>`).

**The defaults do not change.** A run with no new flag emits exactly the line it emitted before, for
the ligand and for the backbone; that is what `test_f940_the_default_command_is_the_one_that_always_ran`
pins.

**The run says which clustering it ran.** `clustering.settings()` goes into `summary.json` as
`cluster_settings` and `methods._cluster_sentence` writes one sentence of the methods section from it,
in both languages: "binding-mode clustering" was the same text for `hieragglo clusters 5` and for
DBSCAN, and those are not the same method. `gui.RULES` greys out every parameter that belongs to
another algorithm, so the window cannot build a command that `analyze` would reject.

**What the scientific review changed before this was merged (F945-F949).** The review ran the real
binary (CPPTRAJ V7.6.2) instead of trusting the tests, and found that the guard of F942 had been
written for the right reason and applied to half the cases. `dme` does not see an 8 A translation
(measured: cluster distance 0.000 against 7.950 for `rms nofit`), yet the run kept saying "it groups
by the POSITION of the molecule in the site" in the script, in `summary.json` and in the methods
section. The rule is now the metric's, not the flag's: whatever does not honour `nofit` cannot
measure a position, so it aborts, and what gets reported is the fit cpptraj APPLIED
(`ClusterCfg.fit_description`). Along with it: a `--cluster-kdist` pass no longer reports a DBSCAN
that never ran, the noise of DBSCAN/DPeaks is read off `clust_*_info.dat` and written under the
tables (otherwise the fractions stop adding up to 1 and nothing says why), and a free mask with
blanks or empty aborts instead of silently becoming "every heavy atom of the system" or "all the
atoms".

**Nothing silent.** cpptraj ignores a keyword its algorithm does not use, so `kmeans epsilon 2.0` ran
with the DEFAULT number of clusters and nobody was told the epsilon had done nothing. Now a
parameter of another method aborts naming the method it belongs to; `hieragglo` with both stopping
criteria aborts (cpptraj does not document which wins); `qrmsd` where the clustering is measured
without fitting aborts (cpptraj has no `nofit` for it, and the binding-mode clustering would quietly
become a conformational one); and `--cluster-sieve-random` gets `sieveseed 42` because cpptraj's own
seed is the wall-clock time, which §2 ("Reproducible: fixed seeds") does not allow.

**Sources.** Every keyword and every default is from `cpptraj help cluster` of CPPTRAJ **V7.6.2**
(the binary AmberTools 26 ships, read on the project's conda env), from the **Amber 2025 Reference
Manual §37.12.5 `cluster`, pp. 852-860**, and from `Amber-MD/cpptraj doc/cpptraj.lyx` (identical in
tag `v7.00.0`, which precedes V7.6.2, and in master V7.17.3). They are listed in
`clustering.SOURCES`. **Deliberately left out**, with the reason in the module docstring: `nocluster`
(in the master manual but **not** in `help cluster` of V7.6.2), `readinfo`/`cnvtset`/
`useframesincache`, the `data`/`euclid`/`manhattan`/`wgt` metric on data sets, the pairwise-matrix
files (`pairdist`, `loadpairdist`, `savepairdist`, `pwrecalc`), `clusterout`/`singlerepout`,
`summarysplit`/`splitframe`, `assignrefs` and `drawgraph`.

**Tests:** `tests/test_f940_clustering_options.py`.

### 5.39 What every analysis is measured ON: water, imaging, masks and reference (2026-12-30, F982, F990-F996)

**What there was.** Every cpptraj script of `analyze` began the same way -`autoimage`, `strip
<solvent>`- and then wrote its masks out: `@CA,C,N` for the fits, `@CA` for the RMSF and the PCA,
`&!@H=` for the heavy atoms. None of it could be reached from the console, and three of those
decisions are scientific ones, not implementation details.

**The water (F990).** `--keep-water all` keeps everything; `--keep-water N` keeps the N solvent
molecules closest to `--keep-water-mask` (the whole solute by default) with the documented `closest
<N> <mask> first`. **The default does not change**: the water and the box ions still go. What
changes is that a study of the waters of the reaction -a bridging water, a water coordinated to a
metal, the shell that has to be displaced- is now possible at all: on a stripped trajectory
`watershell`, `closest`, `radial` against water, `density`, `volmap`, water-mediated hydrogen
bonds, `spam`, `gist` and `diffusion` have nothing to read. `closest` keeps DIFFERENT molecules in
each frame, so the ones kept are written to `analysis/data/closest_rep*.dat`. Refused together
with MM/GBSA (GB is an implicit solvent: the waters would be counted twice).

**The fingerprint (F991).** The stripped trajectory is a cache, and F294 is what happens when a
cache is reused for a question it was not computed for. `strip_source` now carries the water choice
and the imaging anchor; both return nothing when they are the ones that have always run, so the
fingerprint of a default run is unchanged and nobody re-strips a finished analysis after updating.

**The imaging anchor (F992).** cpptraj anchors `autoimage` on the entire first molecule and its
manual says that for densely packed systems that "may not be appropriate", recommending "a small
region which should lie near the center of your system ... in a protein dimer system one could
choose a single residue that is near the center of the interface". `--autoimage-anchor auto`
(default) leaves the bare command for a soluble single-molecule protein and, for a dimer or a
bilayer, MEASURES the anchor: a one-frame pass with one `distance ... noimage` per protein residue
against the PROTEIN, anchoring on the closest to its centre of mass, and refusing to choose one when
the same pass shows the protein in pieces (F1000). `moveanchor` and `mode byvec` are offered
(`--autoimage-moveanchor`, `--autoimage-mode`) and deliberately not turned on: the manual says they
"may help", which is not a measurement.

**The masks (F993, and it closes F982).** `molechestra/analysis/masks.py`, built like the clustering
table of F940: `--fit-mask` (every fit), `--rmsf-mask`, `--pca-mask`, `--rmsd-atoms` (the RMSD
without fitting) and `--contact-atoms`, with the defaults that were already running. "Heavy atom"
is now `constants.HEAVY_ATOMS = "&!@/H"`, by ELEMENT and in ONE place that `masks.py`,
`clustering.py` and `sitecheck.py` read: `@H=` is a name wildcard and also selected the mercury
(`HG`), which was being dropped from the RMSD, the contacts and the clustering.

**The reference (F994).** `--rmsd-ref start|average|first|previous` and `--extra-ref` (a crystal as
one more series, with its own topology and mask). The average is the documented two-pass idiom
(`average crdset` + `rms ref`), because cpptraj has no `rms ... average`.

**Mass weighting (F995).** Criterion, written down and applied: every `rms` that FITS is
mass-weighted and no `rms nofit` is -a fit defines a frame of reference and the physical one is
that of the mass distribution (the Eckart frame); a measurement without fitting is a geometric
distance. `radgyr` keeps its `mass` by definition. `main` already had `mass` on four of the six
fits (RMSD, site, PCA, clustering) and not on the two of the RMSF, so **the only number that
changes by default is the RMSF**. `--no-fit-mass` is not "the old behaviour": it turns the
weighting off in all six. And because cpptraj's single `mass` keyword also weights the value it
reports, `--fit-mask` with anything other than the backbone changes what the reported RMSD IS,
which the MANUAL now says.

**The frame window (F996).** `--start-frame`/`--stop-frame`/`--stride` now count over the whole
replica and not over each chunk of `--chunk-ns`, keeping the phase of the stride across the cut;
when the frame count cannot be read from the NetCDF header it falls back to the old behaviour with
a warning instead of guessing.

**Everything it ran on goes into `summary.json`** under `preparation` (water, anchor, masks,
reference), for the same reason as `cluster_settings`: two runs with different water or a different
fit mask produce tables that look identical side by side.

**What the scientific review caught before the merge** (F998-F1001). (a) The `rms` against the
external reference FITS, and it was emitted before every `nofit` series of the same script, which
were therefore measured in the frame of the crystal: measured on CPPTRAJ V7.6.2, `complejo` went
from 0.4148 to 0.4152 A with the reference being the system itself and from 0 to 32.29 A with it
rotated 90 degrees. `nomod` fixes it. (b) Three sentences of this branch claimed more than the code
did -what `mass` used to be (only the RMSF changes), what `--keep-water` enables (nothing on its
own: no analysis of `analyze` reads the solvent, the flag gives you the trajectory to run cpptraj
on) and where the measured anchor lands in a bilayer (not measured)- and all three were corrected.
(c) The anchor is now measured against the protein with `noimage` and refuses to choose when the
frame shows the protein in pieces. (d) Four silent holes around the new flags (`--extra-ref`
without `rmsd`, `--keep-water N` larger than the solvent, `--stride 0`, a frame window that selects
nothing) now abort with instructions.

## 6. Modes of operation

### 6.1 Holo (with cofactor) — the case of the original protocol
`--cofactor-resname NDP` + cofactor parameters. The centre of the box is the
reactive atom of the cofactor (`--center-atom C4N`), and the pose is chosen by
**productive geometry** (`--select-by distance`, ligand-reactive ↔
cofactor-reactive distance), not by affinity.

### 6.2 Apo (without cofactor)
`--no-cofactor` (or simply not passing `--cofactor-resname`). `is_apo()` in
`context.py` is the only predicate; s01, s04, s07, s08 and s09 consult it.
The active site comes out of **fpocket** and the pose is chosen by **affinity**
(asking for `distance` without a cofactor is an explicit error).

### 6.3 Manual box
`--center-on xyz --center-xyz X,Y,Z --box A,B,C`. It works with or without a
cofactor and **does not run fpocket**. It is the route for someone who already
knows the cavity (e.g. defined it in AutoDockTools).

### 6.4 Cavity selection (fpocket)
- Ranking by fpocket's *Score*; centre = barycentre of the alpha spheres;
  box = extent + `--pocket-pad` (4 Å), bounded to [20, 30] Å.
- `--pockets N`: docking is done in the N best ones and the one with the best
  affinity wins; the poses of each one stay in `dock_out_pocket<rank>.pdbqt`.
- `--review-pocket`: table + interactive choice. `--pocket-min-score S`: filter.
- rank↔file mapping: the `pocket*_vert.pqr` are sorted numerically and are
  paired with the `Pocket N :` blocks of the `_info.txt` (robust to fpocket
  numbering from 0 or from 1).

### 6.5 Protein on its own (`--no-ligand`, 2026-11-16, F165-F167)
Protein (+ cofactor if there is one) without a ligand. An explicit flag, not the
absence of `--smiles`: without either of the two, `all` aborts before `separate`
(F166). `context.no_ligand(ctx)` is the only predicate: `--no-ligand` >
`--smiles` > `meta.no_ligand` of `state.json`; the two flags together abort (also
on re-entry). `cli._run_stage` omits ligprep/recprep/dock/placepose before the
preflight and notes it in `meta.skipped_stages` (not as a done stage: `methods`
reads the done ones). `separate` does not resolve a centre or run fpocket except
with `--center-on`/`--center-xyz`; `param` parameterises cofactor/modres/MCPB;
`assemble`, `tleap` and `validate` (it expects 0 `LIG`) work without a ligand;
`md-inputs` does not change. `analyze` omits what measures the ligand (it aborts
if it was asked for by name) and notes it in `summary.json`. Flags that need a
ligand abort (`context.FLAGS_QUE_NECESITAN_LIGANDO`); the docking ones are
ignored with a warning. Not verified with AmberTools (see F165).

---

### 6.6 Ligand already in the structure (`--lig-in-str RESNAME`, 2026-12-17, F840-F843)
The copy of residue RESNAME in the input structure (a crystal, or a docking
done with another program) is the pose. Module `lig_in_str.py`; predicate
`lig_in_str.active(ctx)` = the flag, or `meta.lig_in_str` of `state.json`.
- **Only coordinates from the file.** The heavy atoms of the chosen copy are
  kept exactly (`separate` -> `lig_struct_raw.pdb`; input H are dropped). The
  chemistry never comes from the geometry (closed decision: the ligand from
  SMILES). Its source, in order (F841): `--smiles` (always wins) > the wwPDB
  CCD definition with its H (the `_chem_comp_atom`/`_chem_comp_bond` of the
  input mmCIF, else `files.rcsb.org/ligands/download/RES.cif` cached in
  `<work>/ccd/`), used with a warning that its protonation is the ideal
  component's > ask for the SMILES after reading the ligand (stdin if there
  is a terminal; otherwise a PreflightError that says what was read). Formal
  charges of a CCD definition: the per-atom column of the component file, or
  (entry mmCIF, which has none) the valence with the CCD's explicit H.
- **Matching (F842, F843).** Same heavy formula, same number of bonds
  perceived by proximity, then every mapping of the template onto the bare
  graph; among different H placements on symmetric atoms the one minimising
  sum(bond order x length) wins (warned, `symmetric_choice`); charges, bond
  orders and H counts from the template; H added with
  `AddHs(addCoords=True)`. A CCD definition carries its R/S and E/Z (only
  where the heavy skeleton supports them) and must reproduce its
  `_chem_comp.formula`. Stereo is
  perceived on the HEAVY atoms only: unspecified in the chemistry -> taken
  from the structure (warned; the effective SMILES carries it); specified
  differently -> abort. Any mismatch aborts in `separate`, before protonate.
- **Flow.** `separate`: every copy of RESNAME leaves the receptor, the centre
  defaults to the ligand (no fpocket), the element column has to be chemical
  elements (`check_element_column`: AutoDock types of a pdbqt — `A`, `HD`,
  `NS`, `OA`, `SA`, plus `NA`/`OS`/`HS` when one of those is there, not `CA`,
  which in AutoDock is calcium too — have their own message; the table of
  elements is RDKit's; a BLANK column is only a warning, because then the
  element is guessed from the first letter of the name), deuterium is counted
  and warned (`input_d_dropped`: neither the isotope nor the experimental D
  positions survive), covalent bonds
  DECLARED in the file (`_struct_conn` covale, PDB `LINK` to a non-metal)
  abort, altlocs follow F8 (recorded; if the chosen conformation does not
  have every atom, F8 completes it from the other one and the pose is a
  COMPOSITE that does not exist in the crystal: `altloc.chosen`,
  `altloc.composite`, a loud warning and a sentence in `methods`). `ligprep`: the SMILES conformer for
  `param` as always (charges on the ETKDG conformer, not on the crystal) plus
  `lig_struct.sdf`, which carries the names of the structure in the tag
  `mdprep_structure_atom_names`; no PDBQT, no meeko. `recprep`/`dock`: skipped
  (`meta.skipped_stages`, never as done stages). `placepose`: writes
  `lig_struct.sdf` in the `.lib` order and checks it ATOM BY ATOM, by name
  (file -> sdf -> `.lib`, through the mapping `_place_from_pose` used): it
  aborts if any heavy atom is further than `lig_in_str.POSE_TOL_A` (0.001 A,
  the 3 decimals of the PDB) from the atom of the file it came from, or if
  its element is another one. A check over the point cloud is not enough:
  two atoms of the same element exchanged keep the cloud (F843, item 7).
  Its honest limit: it verifies that the coordinate of the file reached
  `LIG_pose.pdb` in the atom of the `.lib` that the mapping chose, so it
  CANNOT catch a wrong pose -> `.lib` mapping that keeps the elements
  (`placed[track[i]]` is `pose_xyz[i]` by construction). What covers that is
  the substructure isomorphism, which keeps the bonds, and the bond check of
  `validate`.
- **Rejected combinations**: `--extra-ligand`, `--use-pose`, `--review-pose`,
  `--select-by`, `--flex-residues`, `--n-lig-copies != 1`, `--no-ligand`, the
  same resname as `--cofactor-resname`, another `--ligand-ref-resname`; the
  `redock`/`crossdock`/`modes`/`batch` subcommands. Docking flags: warned and
  ignored.
- **Record**: `separate.extra.lig_in_str` (resname, copy, n heavy, formula,
  md5, `altloc` with `present`/`kept`/`chosen`/`tie`/`composite`, occupancy,
  `input_h_dropped`, `input_d_dropped`),
  `meta.ligand_chemistry` (source; for the CCD: file, date,
  md5, URL), `ligprep.extra.pose_from_structure`, `placepose.extra`
  (`select_by: input-structure`, `pose_source`, `heavy_rmsd_vs_structure_A`,
  `heavy_max_dev_vs_structure_A`, `heavy_worst_atom`).
  `methods` says there was no docking, which altloc was simulated and with
  what mean occupancy (and that a tie makes the choice arbitrary) and, for
  the CCD, the protonation caveat.
- e2e: 3PTB (trypsin + benzamidine) to `md-inputs` in WSL (ANALISIS F840).

## 7. Tool chain (`toolchain.py`)

Three categories, a single source of truth that feeds the installer, the
preflight, the `doctor` and the `environment.yml`:

| Category | What it includes | What mdprep does |
|-----------|-------------|-----------------|
| **AUTO** (14) | gemmi, pdb2pqr, propka, RDKit, Meeko, Vina, Open Babel, **fpocket**, AmberTools 26, NumPy, PDBFixer*, matplotlib*, reduce*, PyYAML* | `mdprep install` installs them (conda/mamba, without registration) |
| **QM** | Psi4, in the separate env `mdprep-qm` | `mdprep install` creates it (`--no-qm` not to); without it, the charges fall back to ABCG2 |
| **MANUAL** (1) | licensed Amber (`pmemd.cuda`) | it detects them and explains *why*, *where from* and **where** to install them |
| **DATA** (0) | — | the published parameters come in the package (`cofactors/published/`) |

(*) optional. None of the MANUAL ones is needed to *prepare* systems.

`mdprep install`: locates mamba/conda → creates or completes the env → installs
mdprep inside it → runs `doctor` **inside the target env** → prints the manual
block.
Flags: `--yes`, `--dry-run`, `--env-name`, `--conda`, `--check`.
`mdprep doctor`: diagnosis only; **exit 2** if something mandatory is missing.

---

## 8. Parameter library (`paramcache.py`)

Location (by priority): `--params-dir` → `$MDPREP_PARAMS_DIR` →
`mdprep/cofactors/` if it is writable → `~/.mdprep/cofactors`.

```
<library>/
  ligands/<RESNAME>-<InChIKey>-q{p|m}<n>-<ff>-<level>/   ← automatic (param stage)
      meta.json  <RES>.mol2  <RES>.frcmod  <RES>.lib
  cofactors/<NAME>/                                      ← mdprep params --add
      meta.json  <NAME>.prep|.lib  <NAME>.frcmod  <NAME>.map
  <name>.prep/.frcmod/.map (+ <name>.json sidecar)       ← loose files (nadph)
```

- **Ligands:** the key identifies the *molecule* (RDKit's InChIKey), not the
  file; if RDKit/SMILES is missing it falls back to the sha256 of the reference
  PDB. Changing charge, force field, charge level (`resp`/`abcg2`) or resname ⇒
  a different key ⇒ it is re-parameterised.
  `--no-param-cache` ignores it; `--refresh-params` recomputes and overwrites.
- **Cofactors:** they are registered by hand once (`mdprep params --add`) and
  are used with `--cofactor NAME`, which fills in
  `--cofactor-prep/-lib/-frcmod/-map/-lib-resname/--cof-reactive` without
  overriding what comes from the console. **Besides**, if a system brings in a
  cofactor without parameters, `param` parameterises it and stores it on its own
  under the key `<resname>-q<charge>-<ff>-<level>-n<atoms>` (§5.6); from then on
  it is reused without recomputing. The other entries (residues, MCPB sites)
  live in `residues/` and `metal_mcpb/`.
- **Environment fingerprint:** each entry stores what it was generated with
  (version of mdprep, RDKit, antechamber and the embedding seed). When reusing
  something made with another environment, a warning is given (F11).
- **Lock per entry:** two runs in parallel cannot write the same entry at the
  same time (F16).
- A package marked `placeholder` warns when it is resolved and **aborts** if it
  reaches tleap.

---

## 9. Error handling

| Exception | Exit | When |
|-----------|------|------|
| `PreflightError` | 2 | a binary/module/file/env is missing, incoherent flags; detected **before** running anything |
| `StageError` | 3 | an external tool returned ≠ 0, or the stage could not be completed |
| `ValidationError` | 4 | a hard check failed (charge ≠ 0, different NATOM, counts, bonds, geometry) |
| `KeyboardInterrupt` | 130 | Ctrl-C |
| other | 1 | unexpected; full traceback to the log |

Cross-cutting mechanisms:
- **Preflight per stage** (`preflight.for_stage`), with dynamic checks:
  fpocket is only demanded if the centre comes out of a cavity.
- **Actionable messages**: each error says what is missing and the command that
  fixes it (`mdprep install`, `mdprep doctor`, `--center-on xyz`…).
- **Hard guards**: PLACEHOLDER in `.prep/.frcmod` ⇒ abort (§11.3); the charge of
  the SMILES and antechamber's `-nc` must coincide; a candidate box that fails
  does not bring down the others but if all of them fail it aborts with the
  detail of each one.
- **`all`** stops at the first failure and prints how to resume
  (`mdprep all --from <stage>`).
- **`batch`/`pool`** add context («stopped at X») without changing the class
  or the exit of the cause (`errors.with_context`, F375).
- **`--config`**: a key that is not an mdprep option, a value that does not
  convert or that is outside `choices` ⇒ `PreflightError` (with a suggestion). A
  single text → value coercer (`config.coerce`) for `--config`, the columns of
  the TSV of `pool` and the inheritance from `state.json` (F374).

---

## 10. Resuming and reproducibility

- Independent subcommands: you can come in at any stage if its inputs are in
  the work dir (table in README §5). On re-entering (`all --from` or a stage on
  its own), what the console does not dictate is recovered from the arguments
  stored in `state.json` (F46, F73). The precedence is that of §2.6 on
  re-entering too: `state.json` beats `--config` and the library (F342; each
  layer notes in `args` what it filled in and `_inherit_args` overrides only
  what came from the layers below; a `--cofactor` typed on the console counts
  as a flag). `--resname` and `--system-name` (the latter in
  `meta.system_name`) are inherited and the `Paths` are rebuilt after
  inheriting (F343, F344).
- F496: each run (`all` and the stage on its own) notes in `state.json`
  (`requested.<stage>`) what it asks of each stage of its plan **before**
  running it; `record()` takes it out of there when it completes it, and a
  skipped stage (`--skip-existing`, or a ligand one without a ligand) too. A
  stage that failed (`failed: true`) or that never started keeps its request,
  and on re-entering that request is inherited, and it beats the args of an
  older completed run of the same stage (the console still wins). Before, only
  completed stages left args: `all --from tleap` after an F234 rebuilt a
  bilayer as a water box, with 3 x 50 ns instead of 1 x 0.1, without a warning
  (the GPU station, 2026-12-06). A `state.json` without `requested` is earlier than
  F496: for the stages of the plan without args a warning is given in the log.
  That is why the failure message of `all` no longer says `[other flags]`: the
  ones that are changed are enough.
  The pending request is inherited only for the stages of the plan (outside the
  plan what is completed rules, which is what is on disk), and
  `pipeline.check_unfinished_upstream` aborts if a stage of the plan reads
  (`DEPENDS_ON`, transitively) from a stage with a pending request that is not
  in the plan (`md-inputs` on its own after a failed `tleap`).
- `all --from/--to`, `--skip-existing`, `--force`. `--skip-existing` skips a
  stage if its outputs exist with the recorded hash, it was done with the same
  arguments (`STAGE_ARGS`, F7) and no stage it reads from
  (`state.DEPENDS_ON`, in a chain) was recorded after it (F187: each
  `record()` raises `seq` in `state.json`; without `seq`, by timestamp). A
  stage that did not record outputs does not invalidate anybody.
- `state.json` stores completed stages, hashes (sha256 of the first 8 MB)
  of inputs/outputs, and `meta` (ligand charge, SMILES, effective centre,
  parameter key, waters, NaCl pairs).
- Scripts generated in `<work>/scripts/*.sh` (reproducible artefact and
  PowerShell→WSL gotcha).
- Logs per run in `<work>/logs/` (complete DEBUG) + console with tee-streaming.

---

## 11. Closed decisions (not to be re-litigated)

1. **Native Ubuntu target.** WSL2 is a supported case, not the main one.
2. **A single conda env `mdprep`** (not the three of the protocol), with
   `ambertools-dac=26` from the `dacase` channel + `source $CONDA_PREFIX/amber.sh`.
3. **`nadph.prep`/`nadph.frcmod` are deliberate placeholders** and tleap aborts
   if it detects them: that guard is not removed. They are not needed: Ryde's
   real parameters are in `cofactors/published/nad-ryde/` (`--cofactor
   nadph-ryde`; unit `NPH`, charge exactly −4.000000, `Errors = 0` with ff14SB),
   and if there are no published parameters `param` computes them from the
   chemistry the mmCIF itself declares (§5.6). That is not fabricating numbers:
   it is computing RESP on the right molecule, and it is noted in the library
   that they are computed and not published. `nadph.map` (48 atoms) is real and
   verified.
4. **The docking ligand is always built from SMILES**, with the charge and
   protonation of the reactive species; never from a geometry PDB.
5. **The cofactor is part of the rigid receptor**, not of the ligand.
6. **Default pose criterion = productive distance** (holo). In apo it becomes
   affinity because the productive geometry is not defined.
7. **Two tleap passes** for the background salt (tleap cannot count waters and
   reuse the number in the same run). Pass 1 stores **two** PDBs: one just
   after `addions` (`ions_p1.pdb`) and that of the solvated system
   (`solv_p1.pdb`). The first one exists because `addions` deletes the
   crystallographic waters that overlap a counterion and tleap **does not
   renumber** what is left: the `mol.N` with which pass 2 deletes each water is
   the position in the PDB **plus** the deleted ones (F206). The deleted ones
   are **named** (comparing the waters of the complex with those of
   `ions_p1.pdb`, in order and at the same coordinates) and the stage
   **aborts** if any of them was in the first shell of a metal according to the
   published M–O cut-off of F189/F190, or if a counterion ended up inside that
   cut-off of a metal even though it deleted nothing (F218).
8. **The console always wins** over `--config` and over the library.

---

## 12. Verification status (what is tested and what is not)

| Level | Status |
|-------|--------|
| Unit tests | **355 pass** (`pytest tests/`): column-based pdbio, Kabsch, AMBER renaming, cofactor map, water count and the rule N=round(waters/370), prmtop (RESIDUE_LABEL/POINTERS/CHARGE), nstlim, fpocket parsing (info/pqr/indices/box), docking candidates + multi-cavity selection + tolerance to the failure of one box, `is_apo`, dynamic fpocket preflight, library keys and round trip, real reuse of the `param` stage, placeholder rejection, tool inventory, CLI; docking presets and convergence; topology mapping and cpptraj formats of the analysis; cofactor aliases and reuse with another resname; protonation overrides and configurable salt |
| Directed simulations | fpocket wiring (`run`→parse→candidates) and multi-cavity comparison verified with synthetic outputs |
| Acceptance tests | 2 new cases (5G6R holo with automatic parameterisation and 5G6R apo) that **can** be run with what the repo ships; the 4 from the IRED project still need their structures |
| CI | `.github/workflows/tests.yml`: unit tests on Python 3.10 and 3.12 |
| Real pipeline | ✅ **run end to end** on 2026-09-09 on the GPU station (Ubuntu 24.04, RTX 5080). See §12.1 |
| `mdprep install` | ✅ **tested against real conda**: it creates the `mdprep` env with the 12 AUTO components and `doctor` gives them all `[ok]` |

### 12.3 Extension of 2026-09-11 (5 requested features) — verified on the GPU station

| What | Verification |
|-----|--------------|
| **Publishable docking presets** (`dockparams.py`) | ✅ real docking on the 3ZDN receptor: 3 runs (seeds 42/7961/15880), top poses within **0.07 Å**, score spread **0.017 kcal/mol** → `converged: true`. 3.7 s of wall time (48 s of CPU on 24 cores) |
| **`mdprep analyze`** (`s12_analyze.py`) | ✅ the 7 analyses on the **6 real 3ZDN trajectories** (2 substrates × 3 replicas × 50 ns, 5,000 frames/replica with `--stride 5`). Correct automatic detection: 478 protein residues, FAD `:479`, LIG `:480`, reactive atoms **N5/C7 recovered from `state.json`** |
| **Configurable protonation** | ✅ `--titration`, `--res-state` (all the titratable ones), `--his-default`, `--ss-cutoff`, `--pdb2pqr-extra`; the defaults (pH 7.4 + PROPKA) do not change |
| **Configurable salt** | ✅ `--salt-mM` already existed with default 150; `--salt-cation`/`--salt-anion` were added and the restraint mask + `validate`'s count follow them (regression test) |
| **Cofactor alias + published parameters** | ✅ the NADPH `.lib` saved as `NDP` is renamed to `NPH` and **tleap loads it**: `UNIT name: NPH`, `Unit is OK`, charge −3.999967, 0 errors. And Ryde's `.prep` loads with **ff14SB** without missing parameters: `NPH` −4.000000 and `NP3` −3.000000, `Errors = 0` |

**What it uncovered, all fixed with a regression test:**

- **F26** — Vina's API carries `energy_range=3.0` **by default** in `energies()`
  and `write_poses()`, so `--poses 20` silently returned only the poses
  within 3 kcal/mol of the best one. It is now passed explicitly and it **warns**
  when Vina returns fewer than those requested (in the real docking: 18 of 20).
- **F27** — `analyze` with a relative `-o` wrote to
  `systems/X/systems/X/analysis` (the default was built from `work`, relative, and
  then joined with `work` again). The same pattern as F17.
- **F28** — `diagmatrix`'s eigenvalue file starts with the
  **average coordinates**; the eigenvalues come after each `****`. Reading
  the first numbers gave coordinates (~50 Å) as if they were eigenvalues, and the
  % of variance came out wrong (13.8 / 0.5 / 0.5 instead of 13.1 / 12.7 / 7.3).
- **F29** — normalising the % of variance by the sum of the **computed**
  eigenvalues (not by the total variance) gave ~100 % with 3 modes out of 1434.
  The trace of the covariance is used instead, obtained as Σ RMSF² over the same
  atoms; identity verified numerically against cpptraj (143.01 = 143.01).
- **F30** — `hbond`'s `avgout` brings `Frac` as a **fraction from 0 to 1**: an
  occupancy of 94 % was reported as «0.94 %». And the **acceptor comes first**,
  not the donor: the two columns were swapped in the report.
- **F31** — `radgyr out` writes **two** columns (`rog` and `rog[Max]`, the
  maximum distance to the centre of mass); the table showed them as if they were
  two radii of gyration.
- **F32** — `nativecontacts`'s `resout` gives residue numbers: the table said
  «480 - 206». They are now translated with the `prmtop` (`CYS206`) and sorted by
  fraction of time, not by number of pairs.

**Incidental scientific finding** (it is not a program failure): in 3ZDN the
reactive distance N5···C7 has a **mean of 3.9–5.0 Å and is below 4 Å only 9–60 %
of the time depending on the replica**, and in rep1 of the RR enantiomer the
ligand reaches 5.8 Å of RMSD. `analyze` warns about it on its own. The poses have
to be looked at before drawing mechanistic conclusions.

### 12.4 Verification of the new defaults — the GPU station, 2026-09-18

None of this was taken on trust from unit tests: it was run against the real
tools.

| What | How it was verified |
|-----|------------------|
| `antechamber -c abcg2` | ✅ AmberTools 26 accepts it; it generated the library entries `LIG-…-qp1-gaff2-abcg2` and `ndp-qm4-gaff2-abcg2-n74` |
| `cpptraj hmassrepartition` | ✅ 4406 solute H at 3.024 amu (water is skipped), **identical total mass** (561,760.05 with and without HMR), original preserved |
| ff19SB + OPC | ✅ `solvateoct mol OPCBOX 10.0`, `Errors = 0`, `frcmod.ionsjc_tip4pew`, charge 0.0002, 109,558 atoms |
| The new `.in` files, end to end | ✅ **sander** on a small system and **pmemd.cuda on 5G6R holo (91,290 atoms)**: mini1/2/3 → heat → eq1…eq5 (the last one `ntr=0`) → md, `rc=0`, 33 s of wall time, production at 300.22 K, `ig` substituted in all three |
| HMR gain | ✅ same system, same chain, same engine: **121.96 → 200.63 ns/day (1.64×)**. It is not the theoretical 2× because the MC barostat and other per-step costs do not scale with `dt` |

**The acceptance suite now pins the force field** with which each number was
measured (`DEFAULT_ACCEPTANCE_FF = gaff + bcc` in `reference_systems.py`): its
job is to reproduce documented measurements, not to follow the default. The case
`5G6R_holo_gaff2` was added with the numbers of the new default, measured on
2026-09-18: **91,290 atoms, 75 salt pairs, 151.68 mM** (0.08 mM above the
protocol band, because of the rounding of `N` over a larger box: a salt pair is
worth ~2.0 mM in this system, so there is no `N` that falls closer).

**Suite inputs (`MDPREP_TEST_DATA`).** The four IRED systems (P53110, PRO3,
DFR1, LYS9) read their structures from `$MDPREP_TEST_DATA/<SIS>/` (if the
variable is not set, from `tests/data/`). They belong to an unpublished project:
they do not go to git. They live in an `mdprep_test_data` folder per machine: on
the PC `%USERPROFILE%\Claude\mdprep_test_data`, on the GPU station `~/mdprep_test_data`
and on the lab server `$MDPREP_VALIDATION_BASE/mdprep_test_data` (the NTFS one).
`tools/acceptance/build_test_data.py <dir>` builds `LYS9/LYS9.pdb` from
`raw/` (chain A of 2AXQ + the 48 NADPH atoms from `PA`) and verifies the
md5 against `manifiesto_md5.txt`; with `--check` it only verifies. To run the
suite: `export MDPREP_TEST_DATA=~/mdprep_test_data` and
`pytest -s tests/test_acceptance.py`. `best_affinity` is the best of the poses
and `chosen_affinity` that of the chosen pose (F130).

**Two pose modes (`MDPREP_ACCEPTANCE_POSE`, F237).** CPU Vina docking
**is not portable between machines** (same binary, same inputs, same seed, the
number of threads does not come into it), so the pose that `placepose` picks by
distance —and with it how many waters `solvateoct` puts in— changes from machine
to machine.

* **`pinned` (default)**: the pose is fixed with `--use-pose` and the number of
  atoms measures solvation. References measured on the GPU station and the lab server on
  2026-11-21: P53110 **87592** (the protocol number, exact), PRO3
  **89987/89990**, DFR1 **30990** (the same `complex.pdb` on both), with a
  tolerance of **1 water**. It bounds the spread between machines to ≤ 1 water
  against DFR1's 9 in automatic mode, but it **makes PRO3 worse** (which in
  automatic mode gave the exact protocol number on both machines) and it **does
  not exercise** the productive geometry criterion: pose #1 need not be one.
* **`auto`**: the automatic criterion and the references of the 2026-06 protocol
  (87592 / 80748 / 31023). The tolerance is loosened to 14 waters **only in
  DFR1**, which is where it was measured to be needed. It exercises `placepose`,
  but its numbers are valid per machine.

On the GPU station both modes pass everything except LYS9, which aborts in `assemble`
because of the input cofactor and that is the correct behaviour (F129).

#### Scientific finding: 5G6R is on the edge of its periodic image

`validate` now measures the minimum separation between the solute and its
periodic copy. Verified by brute force (real atom-atom distance to the 26 images
with a KD-tree; the program's method agrees within 0.15–0.21 Å and always below,
as befits a convex-hull bound):

| System | Minimum separation |
|---------|-------------------|
| 5G6R holo GAFF/TIP3P (**the run documented in §12.1**) | **9.20 Å** |
| 5G6R holo GAFF2/TIP3P | 10.68 Å |
| 5G6R holo ff19SB/OPC | **7.90 Å** ← below the cutoff |

`--buffer 10` in a truncated octahedron does **not** give 20 Å of separation: the
octahedron cuts the corners and this protein is elongated. With `cut=9.0`, the
documented run has zero margin. Before publishing energies it is advisable to
raise `--buffer` to 12–13 Å and redo it, or to declare it explicitly.

> **Refuted (2026-12-11, ANALISIS F672).** That measurement was made on `complex.pdb`, the solute BEFORE
> `solvateoct` rotates it (63.5° in this directory), with the box of the inpcrd. On the coordinates that the MD
> simulates (the inpcrd), the atom-atom brute force gives 26.41 Å for the §12.1 run (directory `5G6R_holo` on
> the GPU station; on `complex.pdb` the same brute force gives the 9.20 Å of the table). The documented run was NOT
> on the edge of its image. The other two rows (10.68 and 7.90 Å) were measured with the same method on
> `complex.pdb`, so they carry the same artefact and are not valid (they were not re-measured; in particular, it is NOT
> established that ff19SB/OPC falls below the cutoff). Also withdrawn are the sentence that `--buffer 10` in an
> octahedron «does not give 20 Å» and the recommendation to raise it to 12–13 Å: they rested on those numbers.

### 12.5 Verification of B (#8–#13) and C#14 — the GPU station, 2026-09-19

| What | How it was verified |
|-----|------------------|
| `--keep-waters site` | ✅ 5G6R: 1 water out of 164 kept, tleap `Errors = 0`, NATOM 91,290 → 91,293 (the 2 H reconstructed), mass +18.016 exact |
| `--keep-ions` | ✅ carbonic anhydrase II (3KS3): catalytic Zn²⁺, `Errors = 0; Warnings = 0`, charge +2.000000, 30,704 atoms |
| `--center-on residues` | ✅ same case: it got the three catalytic His right (A:94, A:96, A:119) |
| `--on-gaps model` | ✅ **3ZDN**: it modelled the 8 residues of the 32-39 gap and **rejected** the 9-residue C-terminal tail. Protein 3,713 → 3,820 atoms and **zero gaps** left. Full pipeline up to `validate`: tleap `Errors = 0`, charge 0.0000, 60,690 atoms |
| SMILES checks | ✅ on the real 3ZDN substrate (`[nH]1c2ccccc2[N@]3[C@@H]1CS[C@@H]3CS`): clean protonation (it does not flag the arylamine or the thiol, which at pH 7.4 are neutral) and the three stereocentres respected by the 3D geometry |
| NAC criterion (C#14) | ✅ on the **6 real 3ZDN trajectories**, see below |

#### Scientific finding: in 3ZDN the productive geometry hardly exists

Hydride transfer C7(substrate)–H6 → N5(FAD). With the full criterion
(distance < 4 Å **and** angle C7–H6···N5 ≥ 150°) over the 6 trajectories:

| system | replica | % < 4 Å | % NAC (150°) | overestimates | mean angle |
|---------|---------|---------|--------------|-------------|--------------|
| RR | rep1 | 9.3 | **0.14** | 9.1 | 84.7° |
| RR | rep2 | 47.4 | **0.46** | 47.0 | 109.5° |
| RR | rep3 | 59.7 | **3.70** | 56.0 | 111.7° |
| SS | rep1 | 14.2 | **1.08** | 13.1 | 119.2° |
| SS | rep2 | 10.8 | **2.54** | 8.2 | 124.3° |
| SS | rep3 | 6.9 | **0.06** | 6.8 | 100.1° |

**The distance alone was overestimating by between 7 and 56 points.** The extreme
case is RR rep3: what looked like 59.7 % of productive geometry is **3.7 %**. The
substrate approaches the FAD, but the hydrogen that is transferred points the
other way almost all of the time (mean angle 85–124°, when an in-line transfer
calls for ~180°).

The result does not depend on the threshold chosen: loosening it to 120° —very
permissive for a hydride transfer— the %NAC stays the same at 1.5–24 %.

This **supersedes** the reading of §12.3 («9–60 % of the time below 4 Å»): that
number was the distance alone. Nor is there clean discrimination between
enantiomers, which says that the sampling is still not enough to predict
selectivity (see the pending convergence and uncertainty item, C#15).

### 12.6 Verification of C#15 and C#16 — the GPU station, 2026-09-19

| What | How it was verified |
|-----|------------------|
| Site detection (C#16) | ✅ 3ZDN: cpptraj `mask (:LIG<:5.0)&!(:LIG)` on one frame; **19 residues** came out in RR and 18 in SS, and they are MAO-N's real active site (TRP86, TRP222, TYR357, PHE374, PHE458, CYS330 — the aromatic cage) without anyone telling it so |
| `maskout` format | ✅ the real header of cpptraj V7.6.2 is `#Frame AtomNum Atom ResNum Res MolNum`; the parser looks for the column **by name**, not by position |
| RMSD referred to the site | ✅ `rms sitio` + `rms ligando_sitio nofit`, emitted AFTER the global `nofit` ones so as not to reorient the frame too early |
| Block averaging | ✅ over the 6 trajectories: g = 43–241 with 5000 frames of 10 ps, that is correlation times of 0.4 to 2.4 ns |
| Bootstrap between replicas | ✅ reproducible (fixed seed) and checked against the Student CI |
| Cosine content | ✅ it detected that PC1 of RR rep2 is worth **0.52**: that mode is diffusion, not a transition |

#### Scientific finding 1: RR and SS are statistically indistinguishable

With the error between replicas in place, the question that remained open in
§12.5 has an answer, and it is negative:

| system | replica | % NAC | NAC frames / 5000 | mean ± SEM | CI95 (t) |
|---------|---------|-------|-------------------|-------------|----------|
| RR | rep1 | 0.14 | **7** | | |
| RR | rep2 | 0.46 | 23 | | |
| RR | rep3 | 3.70 | 185 | | |
| **RR** | | | | **1.43 ± 1.14** | **[−3.46 · 6.33]** |
| SS | rep1 | 1.08 | 54 | | |
| SS | rep2 | 2.54 | 127 | | |
| SS | rep3 | 0.06 | **3** | | |
| **SS** | | | | **1.23 ± 0.72** | **[−1.87 · 4.32]** |

The two intervals **overlap almost completely and both include zero**. With 3
replicas of 50 ns there is no way to say that one enantiomer reacts more than the
other. And it is not a statistical subtlety: the reactive population of RR rep1
is **7 frames** and that of SS rep3 is **3 frames**. You do not compare
enantiomers with 3 events.

#### Scientific finding 2: 50 ns are ~25 independent samples

Block averaging gives `g` = 121–241 for the RMSD and the distances, with frames
every 10 ps: the correlation time is **1.2 to 2.4 ns**. Over 5000 frames that
leaves **21 to 41 independent samples per replica**, that is some 60–120 in the
whole study. That is the number, quantified, by which the current sampling is not
enough: the naive error `sd/√n` was underestimating the uncertainty by a factor
of 11 to 15.

#### Scientific finding 3: the pocket is rigid, the ligand is not

The RMSD of the site (19 residues) is **0.91–1.15 Å** in the six replicas, while
the ligand moves 2.2–4.4 Å **inside** it. And `ligando_sitio` always comes out
equal to or slightly LARGER than the global `ligando` (by 0.02 to 0.32 Å): the
fit over the whole protein, if it did anything, was to favour the ligand. That
is, the ligand's motion is real and not an artefact of the reference frame —
which is exactly what C#16 exists for, to be able to assert it.

### 12.7 Verification of C#17 and C#18 — the GPU station, 2026-09-19

| What | How it was verified |
|-----|------------------|
| Full MM/GBSA | ✅ 3ZDN_RR, MMPBSA.py 14.0, igb=2/mbondi2, 3 replicas × 100 frames, 12 min 44 s |
| Radii and box | ✅ `strip.prmtop` had IFBOX=2 and mbondi; the generated complex comes out IFBOX=0 and mbondi2, checked by reading POINTERS and RADIUS_SET of the prmtop |
| Internal cancellation | ✅ BOND, ANGLE, DIHED and the 1-4 terms give **exactly 0.00** in the three replicas, which is the check that the single trajectory was set up correctly. The report omits them and explains why |
| Cache with parameters | ✅ changing `--mmgbsa-interval` invalidates the cache and says so (`interval: 50 -> 1`); with the same parameters it reuses it |
| HTML report | ✅ 777 KB, **6 embedded figures**, a `grep` for `src=` other than `data:` gives **0**: there is not a single external reference |
| Without matplotlib | ✅ the report is written all the same with the tables and the installation note |

#### Scientific finding 4: RR and SS get to the same place by opposite routes

The MM/GBSA of 3ZDN_RR gives **−26.27 ± 1.55 kcal/mol**, CI95 [−32.96 · −19.58].
What matters is not the value —which cannot be quoted as an affinity— but the
**spread between replicas: 5.3 kcal/mol**, which is larger than almost any
difference one might want to measure between two ligands. And the error between
replicas is **4 times** the one within a replica: averaging more frames of the
same trajectory does not bring it down.

The distance-vs-angle figure of the report let something be seen that no table
showed. Looking **only at the frames that are already below 4 Å**:

| angle | RR (% of the close frames) | SS |
|--------|-------------------------------|-----|
| 90–110 | 34.3 | 13.2 |
| 110–130 | 42.9 | 43.7 |
| 130–150 | 17.9 | 31.3 |
| **≥150** | **3.7** | **11.6** |

The distribution is **unimodal and decays monotonically**: there is no separate
reactive basin that the system visits and leaves. The productive geometry is the
extreme tail of a thermal fluctuation around an orientation that is **not**
productive. That rules out the idea of «the right state has to be found»: the
problem is the mean orientation, not the sampling of a transition.

And it explains why the %NAC of the two enantiomers came out identical (§12.6):

* **RR approaches 3.7 times more often** (38.8 % of the time at <4 Å against
  10.6 %) but when it is close it is **worse oriented** (only 3.7 % of those
  frames passes 150°).
* **SS approaches seldom but orients itself better** (11.6 % of its close frames
  passes 150°).

The two effects cancel almost exactly: 1.43 % against 1.23 % of total reactive
population. It is not a statistical coincidence, they are two different
behaviours that give the same number.

### 12.8 Verification of block D — the GPU station, 2026-09-19

On the real 3ZDN system (60,903 atoms) with minuscule times, against
pmemd.cuda of Amber 26, ParmEd and OpenMM 8.2.

| What | How it was verified |
|-----|------------------|
| Production in chunks | ✅ 4 chunks run with real **pmemd.cuda**, chained through their restarts |
| Resuming | ✅ deleting `md.004.rst` skips the first three and redoes only the fourth |
| Half-finished chunk | ✅ leaving an `md.004.rst.tmp` (simulated interruption), the chunk is redone **in full**: the `.tmp` does not count as done |
| `CLEAN=0` with chunks | ✅ the generated orchestrator does not delete `rep*/` |
| `submit.slurm` | ✅ `bash -n` clean, correct headers, the chain's `sbatch` goes **before** the job |
| `--ntwprt auto` | ✅ it deduced **7483** atoms (the same number measured by hand on the prmtop) and the `.nc` came out with `atom = 7483` |
| Box in the trimmed trajectory | ✅ the `.nc` **keeps `cell_lengths`/`cell_angles`**, so `autoimage` still works. It was the doubt that could have invalidated the whole of `ntwprt` |
| NetCDF header reader | ✅ 7483 / 60903 / 7483 / 60903 on four different real files |
| `analyze` on the trimmed output | ✅ it detected the trimming on its own, used the stripped topology, loaded the 4 chunks in order and produced 40 frames |
| Export to OpenMM | ✅ the generated script **ran the complete protocol** in OpenMM 8.2 on CUDA: minimisation in 3 steps, 100→300 K ramp, barostat switched on afterwards, 2 equilibration chunks and production |
| Export to GROMACS | ✅ ParmEd converted the 60,903 atoms; **4 solute molecules** (7483 atoms) with local indices 1..459, 1..6914, 1..84, 1..26 and the `#include` directives inserted in their `moleculetype` |

#### A false alarm that was worth checking

In the first OpenMM run the volume came out **constant to 13 digits** in the last
frames, which looked like an inactive barostat —that is, NVT disguised as NPT—.
A separate diagnostic showed that the barostat does act (680 → 663 nm³ in 1200
steps), and looking at the whole production log one sees 667.7 → 633.5 nm³ with
the density rising from 0.939 to 0.990: it was 12 ps from fresh coordinates,
still equilibrating, and the last two Monte Carlo moves had been rejected. There
was no bug.

What did turn up on review was real: the script was heating **at NPT and without
a ramp**, when AMBER's `heat.in` is NVT with a 100→300 K ramp. Fixed.

### 12.9 Verification of block E — the GPU station, 2026-09-19

| What | How it was verified |
|-----|------------------|
| `mdprep env` | ✅ it detected 14 binaries with their path, 12 Python modules, the RTX 5080 with its driver and a digest of 61 code files |
| Mixed paths | ✅ it was recorded that `tleap`, `cpptraj`, `antechamber` and `pmemd.cuda` come from `~/amber26` while `parmed`, `vina` and `MMPBSA.py` come from the conda env. A `conda list` alone would have shown half of it |
| `conda env export` | ✅ 5.5 KB of readable output + 19.8 KB of exact URLs |
| `mdprep methods` | ✅ 13 paragraphs and 14 references on 3ZDN, in English and in Spanish |
| `mdprep bundle` | ✅ 275 files, 59.7 MB (zip 10.7 MB); `sha256sum -c` verified the remaining 274 without a single failure |

#### Two defects that appeared on testing it, and they are of the kind that do not fail

**The text asserted GAFF2 about a run made with GAFF.** `state.json` stores the
arguments **serialised as a string**, so a switched-off flag arrives as
`"False"` — and `bool("False")` is `True`. It is exactly the error that
`mdprep methods` exists to avoid, committed by the generator itself. Now
`Datos.arg()` normalises `"True"`/`"False"`, and the force field is read from
`extra['ff']` (what the stage **resolved**) and not from the arguments (what was
**requested**).

**The deposit weighed 518 MB, of which 457 were rubbish.** MMPBSA.py leaves a
`reference.frc` of 152 MB per replica that `keep_files=0` does not delete. It is
now cleaned up at the end of each replica and is also excluded from the package.
The deposit came down to 59.7 MB.

Two smaller ones came out as well: the `ff14SB` citation was being lost silently
because the table uses that key and the value arrived in lower case, and the
`[COMPLETAR]` markers came out in Spanish in the middle of the English text.

### 12.13 Verification of the covalent cofactors — the GPU station, 2026-09-26

| System | Adduct | Result |
|---|---|---|
| 1VAO (vanillyl-alcohol oxidase) | FAD600–His422 through **NE2** → `FHI` | ✅ 99 atoms, charge **−2.0000**, `tleap Errors = 0` |
| 3D2H (bicovalent, `--covalent-link A:104`) | FAD600–His104 through **ND1** → `FHI` | ✅ 99 atoms, charge **−2.0000**, `tleap Errors = 0` (2026-09-26; the second bond was left unmodelled, F78) |
| 3D2H bicovalent, `--am1bcc` (2026-10-13, F78) | FAD600–His104@ND1 → `FBC` + Cys166 → `CYF`, `bond` C6–SG | ✅ FBC **−2.0000**, CYF **0.0000**; `ca–ss` k 213.5, r₀ 1.785 Å (crystal 1.761); 10 dihedrals cross the bond; `validate` OK with the 2 inter-residue bonds in the prmtop and 0 overlaps |

In the two that pass:

- peptide bond to the two neighbours with the ff14SB parameters
  (**490 kcal/mol, 1.335 Å**), identical to those of a bond between standard
  residues of the same system;
- the covalent cross-link parameterised: **`na–c3`, k = 254.8, r = 1.464 Å**;
  measured 1.452 Å in the crystal → 1.475 Å after minimising, that is, it does
  not pull;
- **5 angles and 13 dihedrals** crossing the junction, all generated by
  `parmchk2` on the molecule itself;
- 300 minimisation steps without deforming the adduct (**RMSD 0.33 and 0.28 Å**);
- the charge correction spread over the side chain is **−0.014 e** over
  93 atoms (1VAO) and **−0.033 e** (3D2H): it is rounding, not a patch.

The tautomer came out right in both: in 3D2H the ND1 goes to type `na`
(pyrrole, substituted) and the NE2 to `nd` (pyridine, without H), which is the
correct neutral form of the N-substituted imidazole.

**Tests**: 803 pass (up from 779), 4 skip. New: `test_covalent.py` (24).

---

### 12.12 Verification of the modified residues and the reactions — the GPU station, 2026-09-26

**Eight real systems, end to end up to `validate`** (`mdprep all`), plus
300 minimisation steps with `sander` on each one:

| System | Residue(s) | Result |
|---|---|---|
| 7XG6 ω-transaminase | LLP A180 (Lys-PLP) | ✅ tleap `Errors = 0`, charge **−2.0000** exact, 42 atoms |
| 1ATP PKA | SEP + TPO | ✅ `phosaa14SB`, −2 each |
| 1ATP PKA (variant) | S1P + T1P | ✅ `--res-state`, −1 each, with the atom renaming |
| 3CZO PAL | MDO (MIO) | ✅ charge 0, head N1 / tail C3 |
| 1K55 OXA | KCX (carbamylated Lys) | ✅ −1 |
| 1EMA GFP | CRO (chromophore) | ✅ `xFPchromophores`, −1, 36 atoms |
| 2AHJ NHase | CSD + CSO | ✅ −1 and 0 |
| 1OAC CAO | TPQ | ✅ −1 |
| 1AUK sulfatase | FGL | ✅ **aborts as it should**: the residue is incomplete (CB, OG1, OG2 are missing) and it says so |

In **all** of those that pass: the peptide bond to the two neighbours comes out
with the ff14SB parameters (**490 kcal/mol, 1.335 Å**, identical to those of a
bond between standard residues of the same system), the residue's charge is an
exact integer, and minimisation does not deform it (**RMSD 0.15–0.69 Å** over the
heavy atoms).

In the LLP of 7XG6, the C3–C4–C4'–NZ dihedral goes from −36.3° (crystal) to −0.4°
(minimised): the model takes the Schiff base to coplanar with the ring, which is
**exactly what** the DFT calculations of Dajnowicz 2017 **predict** for the form
with N1 protonated. It is not a strong validation, but it is consistent.

**The reactions, against the two reference systems**:

| What | Result |
|---|---|
| 5G6R with `--reaction imine-reduction` | ✅ it resolves `--cof-reactive C4N`, `--center-atom C4N`, `--lig-reactive 0`; the control distance is **C1 → 3.60 Å**, that is the same atom that had been set by hand |
| 3ZDN with `--reaction amine-oxidation-flavin` | ✅ it resolves `--cof-reactive N5` and `--center-atom N5` on its own (before, both had to be passed); with `--lig-reactive 8` the control distance is **C7 → 3.24 Å**, the documented atom |
| 3ZDN without `--lig-reactive` | ✅ **it aborts**: *"the group '[CX4;H1,H2][NX3,NX4+]' appears 2 times in the ligand (atoms C8, C11): mdprep will not choose for you"* |
| Redox state | ✅ `imine-reduction` + NAP aborts naming the NADP⁺/NADPH difference |

**Tests**: 779 pass (up from 718), 4 skip. New: `test_modres.py` (29) and
`test_reactions.py` (32).

---

### 12.10 Verification of block F — the GPU station, 2026-09-19

| What | How it was verified |
|-----|------------------|
| `modes` on 3ZDN | ✅ RR: 16 poses → **12 modes**; SS: 15 poses → **10 modes** |
| The representative agrees | ✅ mode 2 of RR seeds with pose #3, which is exactly the one the original MD had used |
| `correr_modos.sh` | ✅ `bash -n` clean; it reproduces `--structure`, `--cofactor-resname`, `--smiles`, `--cof-reactive` and `--lig-reactive` of the original system |
| Real `redock` | ✅ with pose 1 of 3ZDN as the reference: pose 1 → **0.00 Å**, the rest between 1.54 and 6.74 Å |
| Consistency between the two | ✅ `redock` gives 1.54 Å between poses 1 and 5, and `modes` groups them in the same mode. They use the same RMSD machinery and they agree |
| GaMD | ✅ `gamd.in` with `igamd=3, iE=1, irest_gamd=0`, `ntcmd=1000000` and `nteb=4000000` (both multiples of `ntave=2000`), `nstlim` covering the three chunks |
| pLDDT | ✅ on a synthetic prediction of 87 residues: detected, 7 residues with pLDDT < 70 named, and `--trim-plddt 50` trimmed the 5 in the tails leaving those in the middle intact |

#### What the 3ZDN modes say

In both enantiomers, **the mode with the best score is not the one with the best
reactive geometry**:

| | best score | best geometry |
|---|---|---|
| RR | mode 1, −6.78 kcal/mol (4.81 Å) | mode 2, 3.24 Å (−6.35 kcal/mol) |
| SS | mode 1, −6.83 kcal/mol (4.30 Å) | mode 3, 3.50 Å (−6.33 kcal/mol) |

The two columns are properties of the **mode**, and within a mode they can come
from different poses: in SS mode 3 has its best score in pose #4 and its best
geometry in #8, which are less than 2 Å from each other. That is why the one with
the best geometry is used for seeding.

The score difference between those modes is 0.4–0.5 kcal/mol, which is within
Vina's error. That is, the ranking does not tell which is the productive mode,
and choosing by affinity would have been choosing badly. The original MD chose
well because `--select-by distance` was used, which is the right criterion for
this question — but that was a decision, not a consequence of the docking.

#### A defect that appeared on testing it

RDKit's `AssignBondOrdersFromTemplate` looks for the template as a
**substructure**. If the redocking reference were a larger molecule that contains
the docked ligand, the match succeeds, the RMSD is computed over the part that
matches and **out comes a number that looks valid and is not**. It was found by a
test that passed ethanol as the template and benzoic acid as the reference: it
did not fail. Now the heavy atoms are compared beforehand and the molecular
formula afterwards.

### 12.11 MD of the binding modes — launched on 2026-09-21

Six systems (3 modes × 2 enantiomers), prepared from the **same docking** that
`mdprep modes` analysed (the system is copied and started at `placepose` with
`--use-pose K`; re-docking could return the poses in a different order and then
pose K would not be the one analysed).

| system | pose | initial reactive dist. | NATOM |
|---|---|---|---|
| 3ZDN_RR_m1 | #1 | 4.81 Å | 60,906 |
| 3ZDN_RR_m2 | #3 | 3.24 Å | 60,906 |
| 3ZDN_RR_m3 | #4 | 4.19 Å | 60,906 |
| 3ZDN_SS_m1 | #1 | 4.30 Å | 60,909 |
| 3ZDN_SS_m2 | #3 | 4.53 Å | 60,909 |
| 3ZDN_SS_m3 | #8 | 3.50 Å | 60,909 |

All six with charge 0.0000, salt 149.9 mM and `validate` OK.

**Protocol**: the publishable defaults (Langevin, MC barostat, stepwise
equilibration) plus three things from block D that make the run viable:

- **HMR** (dt = 4 fs): 1.64× measured → ~41 h instead of ~68 h.
- **`--ntwprt auto`** (7480 of 60,906 atoms): ~20 GB instead of ~324 GB.
- **`--chunk-ns 10`**: 5 chunks per replica, so an interruption costs 45 min and
  not 4 h.

**They are not comparable with the 2026-09-11 run** (that one used Berendsen, a
single equilibration chunk and dt = 2 fs). The valid comparison is **between
modes**, which is the question.

Queued in `~/cola_modos.sh`, waiting for the GPU to be freed (there was another
job of the user's running). It demands the GPU free in **three consecutive
checks** before starting: the other job goes in segments and between one and the
next the GPU is free for a few seconds, so a single check would set the two runs
competing.

```
status:   cat ~/modos_3zdn.status        # on the GPU station
log:      tail -f ~/modos_3zdn.log
abort:    kill $(cat ~/modos_3zdn.pid)
```

It is resumable: if it is interrupted, relaunching the script picks up at the
chunk it was on.

**Supervisor in cron, independent of any session.** `~/monitor_modos.sh` fires
every 30 min from the user's crontab and decides on its own:

1. are the 18 replicas already there? → it writes `~/modos_3zdn.done` and keeps
   quiet for ever;
2. is something running? → it does nothing;
3. GPU free in three consecutive checks? → it launches.

It is **idempotent**, which is what makes it safe for cron: it can fire 48 times
a day without consequences. If the run falls over, the next firing relaunches it,
and since production goes in chunks of 10 ns it picks up where it was instead of
starting from scratch.

Two details that cost one correction each:

- **`pgrep -f cola_modos.sh` is no good for knowing whether it is running**: it
  matches any command line that mentions the script —an ssh, a grep— and a false
  positive there means that the supervisor never relaunches a run that has fallen
  over. The PID file is used, verifying that the process is the one it says it
  is, and as a fallback a `pmemd` whose working directory is one of these
  systems.
- **cron starts with a minimal `PATH`** and without it, it does not find
  `nvidia-smi`. Verified by running the script with
  `env -i HOME=… PATH=/usr/bin:/bin`.

The queue and the supervisor coexist without treading on each other: the queue
launches first (it checks every 2 min), the supervisor is the safety net.

```
crontab:  crontab -l
remove:   crontab -l | grep -v monitor_modos | crontab -
```

> **⚠ THIS RUN IS NO GOOD (reviewed on 2026-09-27).** It finished in 26 h (5 of 6
> systems; `3ZDN_SS_m2` did not even start), but **all six** carry a peptide
> bond of **12.8 Å** across the 32–39 chain gap: `correr_modos.sh`
> did not repeat `--on-gaps ter` when re-entering through `placepose`. See F46 and F47 in
> ANALISIS.md. The six were archived in
> `systems/_invalido_modos_2026-09-27/` (with a `NOTA.md` that explains why) and
> **were redone**: see §12.14.

**What to do when it finishes**: `mdprep analyze` on each one with the same
`--nac-triplet 'LIG@C7:LIG@H6:FAD@N5' --nac-angle 150`, and compare the %NAC
between modes with the CI95 that it computes on its own (§5.9). If one mode
separates out, it is a prediction; if they all overlap, this level of theory does
not tell which is the productive mode — and that is also a result.

### 12.14 MD of the modes, redone with the modelled loop — 2026-09-27

It replaces §12.11. The six old systems are in
`systems/_invalido_modos_2026-09-27/` as evidence of the failure, not as a
result.

**How it was redone.** `--on-gaps model` acts in `separate` (PDBFixer runs on
`full.pdb`, before separating), so **it cannot be applied by re-entering through
`placepose`**: the bases had to be prepared from scratch, and therefore re-docked.

1. `3ZDN_RR_loop` complete from `separate` with `--on-gaps model`. PDBFixer
   modelled the **8 residues of the 32–39 gap** and rejected the 9-residue
   C-terminal tail (an end, not an internal gap). Protein 3,713 → **3,820 atoms,
   zero gaps**.
2. `3ZDN_SS_loop` by **copying** `3ZDN_RR_loop` and re-entering through `ligprep`
   with the SMILES of the other enantiomer, so that the two share the same
   modelled loop (PDBFixer is not deterministic: prepared separately, the Cα of
   32–39 differed by up to ~4 Å). `protein_amber.pdb` with the same md5 in both.
3. Docking `--dock-preset exhaustive` (exh=64, 5 runs) on both, for symmetry of
   treatment. RR **converges** (0.04 Å, 0.012 kcal/mol); SS does **not**, not
   even at exh=256 — see ANALISIS.md: they are two poses 2.7 Å apart that Vina
   does not tell apart, and it is a result, not a defect.
4. `mdprep modes` on each one and its `correr_modos.sh` for the 3 modes with the
   best score.

| system | mode ← pose | affinity | reactive dist. | NATOM |
|---|---|---|---|---|
| `3ZDN_RR_loop_m1` | 1 ← #1 | −6.79 | 4.79 Å | 59,923 |
| `3ZDN_RR_loop_m2` | 2 ← #3 | −6.28 | **3.21 Å** | 59,920 |
| `3ZDN_RR_loop_m3` | 3 ← #5 | −6.08 | 4.06 Å | 59,923 |
| `3ZDN_SS_loop_m1` | 1 ← #5 | −6.51 | 3.96 Å | 59,923 |
| `3ZDN_SS_loop_m2` | 2 ← #3 | −6.64 | 4.58 Å | 59,923 |
| `3ZDN_SS_loop_m3` | 3 ← #12 | −5.84 | **3.42 Å** | 59,923 |

All **eight** systems (2 bases + 6 modes): `validate` OK, charge 0.0000,
**0 bonds > 2.5 Å**, `ntwprt = 7588`, 5 chunks of 10 ns, HMR with dt = 0.004.

The finding of §12.10 is reproduced with the modelled loop: in both enantiomers
**the mode with the best score is not the one with the best reactive geometry**
(RR: mode 1 vs mode 2; SS: mode 1/2 vs mode 3), and the score difference is
within Vina's error. In SS, `modes` also warns that mode 4 (3.403 Å) has a better
geometry than the chosen mode 3 (3.419 Å) — 0.016 Å, a tie.

**The numbers change little with respect to the original docking** (RR mode 1:
−6.79/4.79 Å now against −6.78/4.81 Å before), which was to be expected: the loop
is ~30 Å from the active site. What changes is that the protein now does not have
an invented covalent bond.

**The modelled loop has to be declared in the methods** (`mdprep methods` does
it): residues 32–39 reconstructed with PDBFixer, not experimental data.

**Queue and supervisor** (put together on 2026-09-27, the MD **has not started
yet**):

| file | what it is |
|---|---|
| `~/pruebas_mdprep/cola_3zdn_loop/cola_modos_loop.sh` | the 6 systems in series; `ESPERA=1` waits for a free GPU, `ESPERA=0` starts right away. Status in `cola_3zdn_loop/modos_loop.status`, log in `.log`, pid in `.pid`. Resumable by chunks |
| `~/pruebas_mdprep/cola_3zdn_loop/monitor_modos_loop.sh` | cron supervisor (every 30 min, **already installed**): if the GPU is free and stable it launches the queue; if it falls over, it relaunches it; idempotent |
| `~/pruebas_mdprep/cola_3zdn_loop/pausa_otro_loop.sh` | it freezes the machine's other job, runs the modes and resumes it (with a safeguard of `MAX_H=60` h). It is what was used on 2026-09-25 |

Since 2026-10-01 everything the sessions left in the GPU station's home (tests, queues, logs) lives in `~/pruebas_mdprep/`: the tests by topic (`f5_test`, `gui_test`, `mcpb_puente`, `cross_test`, `modres_test`, `resp_test`), the active queue (`cola_3zdn_loop/`, with the cron already pointing there) and the old material in `historico/`. Index in `~/pruebas_mdprep/LEEME.txt`.

The GPU is busy with another job (`.claude-science`, 9 replicas at 500 ns,
~63 chunks × 4 h ≈ **10 days**), so the supervisor is not going to find it free
on its own. The two ways out are the usual ones: wait, or
`bash ~/pausa_otro_loop.sh <pid-driver> <pid-pmemd>` as on 25/09.

### 12.1 First real run — the GPU station, 2026-09-09

Structure: **5G6R** (imine reductase from *A. oryzae*, with NDP/NADPH).
Ligand: dihydro-β-carboline iminium, `C1=[NH+]CCc2c1[nH]c1ccccc21`.

| Run | Scope | Result |
|---------|---------|-----------|
| **A — holo** | `separate` → MD | ✅ complete. Docking: 20 poses, best −6.77 kcal/mol. Pose chosen by **productive geometry**: #7, C1↔C4N = **3.51 Å** (#1, the one with the best affinity, was at 5.66 Å). NADPH parameterised by mdprep (§5.6). `prmtop` of **87,337 atoms**, charge **0.0001**, NDP=2, **salt 150.82 mM**; MD on GPU 3 min 39 s |
| **B — apo** | `separate` → MD | ✅ complete. fpocket → 2 cavities docked; `prmtop` of **84,223 atoms**, **charge −0.0000**, 25,143 waters, 79 Na⁺/68 Cl⁻, **salt 150.10 mM**; MD on GPU 3 min 29 s, 273.6 ns/day, stable (300.15 K, density 1.019) |

With the library already populated, **preparing either of the two systems from
scratch takes 12 seconds**: neither antechamber nor sqm is re-run.

The holo run reaches `tleap` **without** Ryde's parameters: the placeholders
still abort (§11.3), but they are no longer needed.

Evidence (`validation.json`, `pockets.json`, `dock_candidates.json`,
`pose_table.json`, `state.json`, logs) in the internal results tree of
that run (kept out of the public repository).

**What it uncovered** (detail in `ANALISIS.md`): F17 the whole AmberTools
stretch failed with a relative `-o` · F18 the ligand was parameterised **as if
it were saturated** · F19 `--select-by distance` never chose between poses · F20
`placepose` could not read antechamber's `.mol2` · F21 `fpocket` moved conda
channel. All five are fixed and have a regression test.

---

### 12.15 Results of the 3ZDN modes (the lab server) — 2026-10-14

The 6 `3ZDN_{RR,SS}_loopv2_m{1,2,3}` × 3 replicas × 50.6 ns finished on the lab server on
2026-10-14 at 01:29 (73 h; RTX 2080 SUPER, pmemd26, HMR 4 fs; mean T 300.19–300.25 K).
`mdprep analyze --reactive-pair 'LIG@C7:FAD@N5' --nac-triplet 'LIG@C7:LIG@H6:FAD@N5'
--nac-angle 150 --stride 5` (2500 frames per replica). Mean across replicas and CI95 t (n = 3;
the percentile bootstrap does not leave the observed range and is not used):

| system | d C7–N5 (Å) | % d ≤ 4 Å | % NAC |
|---|---|---|---|
| RR_m1 | 4.65 [4.16; 5.14] | 0.51 [0.09; 0.92] | 0 |
| RR_m2 | 4.11 [3.52; 4.70] | 43.9 [−21.4; 109.2] (54.6 / 14.0 / 63.2) | 0.013 [−0.04; 0.07] |
| RR_m3 | 4.80 [4.39; 5.21] | 0.31 [−0.39; 1.01] | 0 |
| SS_m1 | 4.00 [3.92; 4.08] | 51.2 [41.5; 60.9] | 0.027 [−0.09; 0.14] |
| SS_m2 | 4.57 [4.44; 4.71] | 0.48 [0.12; 0.84] | 0 |
| SS_m3 | 4.18 [4.07; 4.29] | 27.2 [8.9; 45.5] | 0.13 [−0.44; 0.71] |

Reading: the distance separates the modes (RR_m2, SS_m1 and SS_m3 come close to the N5;
RR_m1, RR_m3 and SS_m2 almost never drop below 4 Å), but the %NAC does not distinguish any
of them from zero: the C7–H6···N5 angle ≥ 150° is almost never met. RR_m2 is not converged
between replicas (high CV). Table: `tabla_final.txt`, in the 3ZDN queue folder of the lab server;
detail per system in `analysis/RESUMEN.md`. The "preliminary" CIs of 2026-10-13 in STATUS were
the range of the replicas (bootstrap), not the CI95 t.

### 12.15 bis. Re-analysis with the right coordinate: d(H6···N5) — 2026-10-15

The analysis in §12.15 was measuring the **wrong atom**. In the oxidation of an amine by a
flavin what is transferred is the **hydride**, so the reaction coordinate is d(H6···N5), not
d(C7–N5). Verified in the topology: `LIG@C7` is the aminal carbon (bonded to N1, N2, C8 and
H6, type `c5`) and `LIG@H6` is its only H (type `h2`).

Same trajectories, nothing re-simulated: the already cached `rep*_strip.nc` were reused
(`mdprep analyze --analyses dist --analysis-dir analysis_h6 --reactive-pair
'LIG@H6:FAD@N5' --nac-triplet 'LIG@C7:LIG@H6:FAD@N5' --nac-cutoff 2.75 --no-html`;
1-2 s per system). Threshold 2.75 Å = sum of **Bondi** van der Waals radii,
*J. Phys. Chem.* **68** (1964) 441 (H 1.20 + N 1.55), which is the vdW contact criterion of
the original NAC definition. Mean across replicas and CI95 t (n = 3):

| system | d H6···N5 (Å) | minimum d (Å) | % d ≤ 3.5 Å | C7–H6···N5 angle (°) | % NAC (2.75 Å and ≥120°) |
|---|---|---|---|---|---|
| RR_m1 | 5.70 [5.28; 6.12] | 4.95 | **0** | 12.6 [0.1; 25.1] | 0 |
| RR_m2 | 3.98 [3.05; 4.90] | 2.52 | 21.5 [−26.9; 69.9] | 89.4 [70.2; 108.6] | 0.96 [−1.9; 3.8] |
| RR_m3 | 5.82 [5.46; 6.17] | 4.88 | **0** | 18.0 [8.9; 27.2] | 0 |
| SS_m1 | 3.86 [3.77; 3.94] | 2.41 | 20.6 [14.2; 27.1] | 89.6 [89.5; 89.7] | 0.23 [−0.18; 0.63] |
| SS_m2 | 5.64 [5.50; 5.77] | 4.93 | **0** | 11.5 [6.8; 16.1] | 0 |
| SS_m3 | 3.74 [3.61; 3.87] | 2.43 | 30.3 [16.4; 44.2] | **107.4 [99.3; 115.5]** | 0.95 [−1.3; 3.2] |

**What changes with respect to §12.15.** The heavy atom *favoured* the non-productive modes:

| mode | d(C7–N5) | d(H6···N5) | Δ |
|---|---|---|---|
| RR_m1 | 4.65 | 5.70 | **+1.05** |
| RR_m3 | 4.80 | 5.82 | **+1.01** |
| SS_m2 | 4.57 | 5.63 | **+1.06** |
| RR_m2 | 4.11 | 3.98 | −0.13 |
| SS_m1 | 4.00 | 3.86 | −0.14 |
| SS_m3 | 4.18 | 3.74 | −0.44 |

The **sign of Δ is diagnostic**: if d(H···A) > d(C–A) the hydride points *the other
way* (angle 12–18°, the N5 ends up on the C7 side), and if it is smaller it points *towards*
the acceptor. The range between modes goes from 0.80 Å to **2.08 Å (2.6×)** and stops being a
continuum: there are now two groups separated by a **gap of 1.66 Å**. Three modes
(RR_m1, RR_m3, SS_m2) are classified as non-productive **without ambiguity**:
0 % of the time below 3.5 Å, minimum distance ~4.9 Å over 50 ns and maximum angle 35–50°,
all with narrow CI95. With d(C7–N5) those same modes seemed to be at 4.6–4.8 Å, that is,
"almost" productive.

**The angle stopped being saturated.** With the §12.15 criterion (≥150°) there were **13 NAC
frames out of 45,000** across the six systems, concentrated in isolated replicas: the metric
was at its detection floor. Asking for ≥150° is asking for a **transition-state-like**
geometry, and a ground-state MD at 300 K does not sample the top of a 15–20
kcal/mol barrier. With the angle measured **as a distribution** (no threshold in the
criterion) it does discriminate: SS_m3 107.4° [99.3; 115.5] against SS_m1 89.6° [89.5; 89.7],
**CI95 that do not overlap**.

**Experimental anchor** (Villamil *et al.*, *ACS Omega* **8** (2023) 42114,
doi:10.1021/acsomega.3c03223): (+)-2a is the substrate **recovered unreacted** and is
assigned **(R,R)**, so the enzyme oxidises the **(S,S)** faster. What comes out: the two
best modes are **SS** (SS_m3 and SS_m1), the best one on both coordinates at once is
**SS_m3**, and the only RR mode that comes close (RR_m2) is also the worst converged of the
six (CI95 of the mean 3.05–4.90 Å). That is, the ranking **agrees with the experiment**,
as a qualitative ordering.

**How far this goes, spelled out so that it is not overinterpreted.** The experimental
selectivity is ΔΔG‡ = RT ln E with RT = 0.5962 kcal/mol at 300 K. With the yield as a proxy
for (1−c) in E = ln[(1−c)(1−ee)]/ln[(1−c)(1+ee)]: 90 % ee with 31 % → E ≈ 6.6 →
**1.12 kcal/mol**; 94 % ee with 44 % → E ≈ 23 → **1.87**; the scale-up (89 % ee, 35 %) →
E ≈ 7.9 → 1.23. That is, **1 to 2 kcal/mol** (and it is a lower bound: the isolated yield
underestimates the recovered substrate, which underestimates E). Translating populations with
ΔG = −RT ln P **does not resolve that scale**: the %NAC at 120° gives 2.77 kcal/mol for RR_m2
and 2.78 for SS_m3 (indistinguishable), and SS_m1 comes out 0.86 kcal/mol **worse** than
RR_m2, that is, with the **opposite sign** to the experiment. The classical geometric proxies
order the modes but do **not** give a ΔΔG‡ comparable with E; for that the barrier is needed
(QM/MM), not the ground-state population. The paper's MM-GBSA points in the
same direction: it gives (R,R) binding **more strongly** (−39.0 against −31.9 kcal/mol),
because in a kinetic resolution what rules is kcat/KM and not the Michaelis complex.

**Two reservations about the model, measured.**
1. **Chain A alone** (the paper modelled A and B). Measured on the 3ZDN from the PDB: the
   nearest atom of another subunit is **13.58 Å** from the FAD of A, **17.56 Å** from the
   reactive N5 and 18.24 Å from Phe382. The active site is **not** at the dimer interface,
   unlike 5G6R (§12.x). Phe382, the residue the paper names as the one that clashes with
   (R,R), **is** in our model and falls inside the detected site (`analysis/site.dat`
   lists it at < 5 Å from the ligand). It remains a bounded reservation: if the mouth of the
   **entrance tunnel** falls on the interface side, a monomer might not represent the access
   route well, which is exactly where the paper locates the selectivity.
2. **The variant.** 3ZDN is **not** the wild type: it is the **D11-C** mutant (11 mutations,
   primary citation *JACS* 2013, "Engineering an Enantioselective Amine Oxidase for the
   Synthesis of Pharmaceutical Building Blocks and Alkaloid Natural Products"), and its
   biological unit is a C2 homodimer. That is, we are simulating the **same engineering
   lineage** that the experiment uses, not a distant template: the paper's homology model
   (MODELLER from 3ZDN) was to rebuild what is missing in the crystal. It remains
   unconfirmed whether the D11 of the whole-cell screening is exactly D11-C; the sources
   consulted use "D11" for different constructs and it was not resolved, so nothing is
   claimed.

Table: `tabla_h6.txt`, in the 3ZDN queue folder of the lab server; raw data in
`systems/3ZDN_*_loopv2_m*/analysis_h6/data/`. The §12.15 analysis was left intact in
`analysis/`.

### 12.16 MD of the systems with non-bonded metals (the lab server, 2026-11-12)

What §14.3 asked for: taking the systems of the metal campaign beyond `validate`. 3 replicas
× 50 ns per system (HMR 4 fs, Li/Merz 12-6 ion, `--keep-ions`, F111 salt), `analyze --stride 5`
(2500 frames per replica) and the distances of the `metalc` pairs from the mmCIF
(`tools/validation/metal_first_shell.py`, which measures the atom the deposit names and, since
2026-11-13, also the sibling O of a carboxylate and the minimum of the two).
Data in `$MDPREP_VALIDATION_BASE/validacion_20261111/md_metales/s_*/analysis/`. The probe docked into
each site leaves in all the replicas and contributes nothing.

- **1CLL (calmodulin, 4 Ca²⁺):** the four sites hold. In 23 of the 24 pairs the per-replica
  mean is within ≤ 0.3 Å of the crystal (Ca-O means 2.34-2.58 Å; SD almost always 0.06-0.14).
  Site 4 is the exception: Asp129 OD1 3.47/3.07/2.34 Å and Asp131 OD1 2.97/2.96/3.52 Å
  (rep1/2/3; crystal 2.31 and 2.44), SD 0.6-0.9: the OD1 leaves and comes back.
  **Re-measured on 2026-11-13 with the sibling O:** it is a rotation of the carboxylate, not a
  loss. min(OD1, OD2) gives Asp129 2.33-2.34 ± 0.06 Å and Asp131 2.35 ± 0.06 Å
  in the three replicas (maximum 2.57-2.63 Å; n = 2500 frames per replica): there is always a
  carboxylate O in the first shell (in the Glu that the crystal gives as bidentate, the
  minimum does not measure the loss of one O and the two raw rows are read). Backbone RMSD 4.0-6.2 Å, because of the flexible central helix.
- **4AZU (azurin, Cu²⁺, chain A only; His46/His117 HIE and Cys112 CYM, as F114 gives):** the Cu
  does not leave, but the first shell **contracts**: Cu-N(His46) 1.85-1.86 ± 0.05 Å (crystal 2.00),
  Cu-S(Cys112) 1.82-1.83 ± 0.03 (crystal 2.27) and Cu-N(His117) 1.85-1.86 ± 0.05 (crystal 2.11),
  the same in the three replicas. The Cu-S comes out 0.45 Å short. At this site (n = 1 system,
  3 replicas) the 12-6 ion does not preserve the crystal geometry; the water test of §14.3 did
  not include Cu, so it is not known how much comes from the ion and how much from the site.
  For a blue copper the bonded model is preferable (`--metal-sites mcpb`, §5.25), which remains
  to be tested here. Stable backbone: RMSD 0.93-1.17 Å.
- **1CA2 (carbonic anhydrase II, Zn²⁺): the first MD is of no use for the site.** It came from a
  protonation earlier than F114 and His119, which in the crystal coordinates through ND1, ended
  up HIE with the ring rotated (the protonated NE2 at 2.80 Å from the Zn). It was re-prepared
  with the current code (His119 through ND1 at 1.91 Å) and run again (below).
- **1CA2 re-prepared with F114 (2026-11-13; His94/His96 HID, His119 HIE, 3 × 50 ns, 12-6 ion,
  without the Zn water): the Zn's His₃ site does not hold.** `metal_primera_esfera` (mean ± SD
  per replica, n = 2500 frames): Zn-His96 NE2 2.13-2.15 ± 0.10-0.12 Å in all three (crystal 2.10);
  Zn-His94 NE2 2.19 ± 0.12 in rep1 but 4.27 ± 0.30 and 4.95 ± 0.84 in rep2/rep3 (crystal 2.00);
  Zn-His119 ND1 4.21-4.36 in all three (crystal 1.91).

  **What takes its place** (heavy atoms at ≤ 3.0 Å from the Zn, cpptraj `mask`; PDB numbering). The
  `ntwprt` trajectory does not carry water: the protein was counted in 500 frames per replica
  (stride 25) and the waters only in **6 snapshots** per replica (the complete restarts eq5 and
  `md.001-005.rst`).

  | replica | protein (in 500/500 frames) | waters (in 6/6 restarts) | total |
  |---|---|---|---|
  | rep1 | His94 NE2, His96 NE2 | 4 | 6 |
  | rep2 | His96 NE2, Glu106 OE1, Thr199 OG1 | 3 | 6 |
  | rep3 | His96 NE2, Glu106 OE1 and OE2, Thr199 OG1 | 2 | 6 |

  Distances (mean ± SD, n = 500): rep2 Zn-OE1(Glu106) 1.80 ± 0.04, OE2 3.33 ± 0.09 (monodentate),
  Zn-OG1(Thr199) 2.08 ± 0.10; rep3 OE1 1.81 ± 0.05 and OE2 1.84 ± 0.06 (genuinely bidentate), OG1
  2.12 ± 0.13 Å. The Zn goes from tetrahedral to 6 neighbours at ≤ 3.0 Å in the six snapshots of each
  replica, and what comes in are waters and the second-shell O donors that in the crystal build the
  Zn-OH network: Glu106 (4.68 Å in the crystal, centre of OE1/OE2) and Thr199 OG1 (3.83 Å). The Zn-O of
  1.80 Å are short for a carboxylate. **When:** before production. In the restarts of each
  stage the three His are at 1.85-2.0 Å after mini1-3, heat and eq1 (restraints of 5 kcal/mol/Å² on
  the whole solute, Zn included); His119 leaves in eq2 (2 kcal/mol/Å²) in rep1 and rep2 (and His94 in rep2,
  with Glu106 and Thr199 already at 2.0-2.3 Å), and in eq4 (0.5) in rep3.

  **Reading, bounded by the missing control.** The system started **without the Zn water**
  (`crystal_waters` 0, `--keep-waters` defaults to `none`; `--zn-water oh` only acts on the bonded
  models): the Zn started with three ligands and a hole, and it is to be expected that Glu106 and Thr199 fill it.
  With these data «the 12-6 does not hold a His₃-Zn site» cannot be separated from «the site started
  without its water» (scientific review of 2026-11-13). What can be said (n = 1 system, 3 replicas):
  **prepared this way** (12-6, without the site water), the 1CA2 site is not preserved. Missing
  controls, in this order: the same system with `--keep-waters site` (and measuring that the O of that
  water stays at ≤ 2.2 Å from the Zn), and the bonded model: ZAFF has centres 6 and 7 (His₃ + H₂O / OH⁻,
  parameterised from 1CA2 itself; §5.20). Data: `md_metales/s_1CA2_zn_f114/analysis/metal/{resumen.txt,
  ocupacion/}`; scripts `md_metales/zn_ocupa.sh`, `zn_eq.sh`, `zn_glu.sh`.

- **Controls (prepared on 2026-11-13, in the lab server's GPU queue; results pending).** Scripts in
  `tools/validation/metal_controls/`. Same recipe as `s_1CA2_zn_f114` except for what is said.
  - **A, `s_1CA2_zn_aguasitio`:** 12-6 with `--keep-waters site` (1 water comes in, the Zn's HOH 263, at
    2.087 Å). Pose 1 of the probe falls on that water (**F157**, closed on 2026-11-18 with
    `--dock-waters`, §5.8; also in `s_1CA2_zn_f114`, which
    started with the ethanol at 3.15 Å from the Zn), so pose 3 goes instead (4.18 Å from the water). `--ntwprt off`
    to have the water in the trajectory. The Zn-O distribution of that water is measured, and the occupancy of
    any water O at ≤ 2.4 Å from the Zn (N/O cutoff of `metalsites.CUTOFF_ZN`), not only the original
    molecule: it can exchange.
  - **B, `s_1CA2_zn_zaff`:** ZAFF centre 6 (His₃ + H₂O; HD4 His94, HD5 His96, HE2 His119, WT1).
    Peters et al. 2010 (JCTC 6:2935, PMC2941202) parameterise **both** states of the 1CA2 water
    (centres 6 and 7) and do not choose; they say that the Zn-O spread in the PDB (2.19 ± 0.22 Å) shows that
    both exist. H₂O was chosen so that A and B have the same species at the site (in 12-6 there is no
    hydroxide). Declared limitations: since ZAFF 6 comes from 1CA2 itself, B is a positive control of
    the protocol and not an independent validation; A and B also differ in the charges of the site His;
    in the equilibration the WT1 of B is restrained with the solute and the water of A is not (mask
    `!:WAT,iones`), and it was in eq2-eq4 that `s_1CA2_zn_f114` broke: the restarts of each
    stage are measured; with HMR the WT1 receives redistributed mass and does not carry SETTLE.
    The first run (`P9z_11`, 2026-11-15) aborted in the pmemd.cuda heat because of the H1-H2 bond
    of the WT1 (**F180**); it was rebuilt from `tleap` in `s_1CA2_zn_zaff_f180` (WT1 with a flexible
    H-O-H angle, ZAFF.frcmod's `HW-O1-HW`) and queued as `P9z_11b`. Another difference with A: the
    water of A is rigid (SETTLE) and the WT1 of B is not.
  - **4AZU, `s_4AZU_cu_mcpb`:** Cu²⁺ bonded with MCPB.py + Psi4 (UKS doublet, small model
    optimised, B3LYP/6-31G\*). Bonded first shell His46, Cys112, His117 (MCPB's 2.8 Å cutoff):
    Met121 SD and Gly45 O are left non-bonded and are measured separately. Before the MD, Cu-S/Cu-N
    of the optimised model have to be compared with the crystal: the MD is going to reproduce the QM in
    vacuum. QM on the GPU station; `encolar_4azu_mcpb.sh` queues it when it finishes (the GPU station and the lab server do not
    see each other: the system goes through the PC).
  - Along the way: **F155** (`metal_primera_esfera` never measured the metal's water) and **F156** (with
    `--chains`, the metals of the other chains blocked the guard except with `--keep-ions`).

- **Results of the controls (the lab server's GPU queue, 14-15/11; harvested on 2026-11-16).** The two that
  ran finished with rc = 0 (`cola_gpu/cola.status`: `P9z_10_1CA2_aguasitio` 476 min,
  `P9z_12_4AZU_mcpb` 352 min). **B (`s_1CA2_zn_zaff`) failed** after 6 min (rc = 255, `cola_gpu/fallidos/`)
  because of a SHAKEH defect (**F180**); the rebuilt `P9z_11b_1CA2_zaff` finished on 16/11 at 22:19 (rc = 0,
  480 min) and was harvested on 17/11 (last point of this list). Mean ± SD per replica,
  3 × 50 ns, n = 2500 frames per replica (stride 5) except where stated.
  - **A, 1CA2 with the site water: the water does not save the site.** `md_metales/s_1CA2_zn_aguasitio/
    analysis/metal/resumen.txt`: Zn-His96 NE2 2.13-2.15 ± 0.10-0.12 Å (crystal 2.10) in all three;
    **Zn-His94 NE2 5.20 ± 0.92 / 4.77 ± 0.70 / 4.27 ± 0.25** (crystal 2.00) and **Zn-His119 ND1
    4.21 ± 0.19 / 4.16 ± 0.17 / 4.25 ± 0.14** (crystal 1.91; production minima 3.58-3.72 and
    3.65-3.69 Å: they never come back). No better than without the water (`s_1CA2_zn_f114`): His94 leaves in 3/3 (previously 2/3)
    and His119 in 3/3, as before; one replica of difference is not enough to say «worse». The original water (HOH 263) stays in
    rep2 and rep3 (1.89 ± 0.05 and 1.97 ± 0.08 Å) and leaves in rep1 (32.9 ± 8.3, minimum 3.80), but in all three
    there is water at the site: `watershell` gives **2, 2 and 3 waters at ≤ 2.4 Å from the Zn in the 2500 frames** of each
    replica (`aguas_zn_rep*.dat`). **What takes its place** (`analysis/metal/ocupacion/resumen_ocupacion.txt`,
    `tools/validation/metal_controls/zn_occupancy_sitewater.sh`; heavy atoms at ≤ 3.0 Å, 500
    frames per replica with the water in the trajectory because this run does not use `ntwprt`): in the three
    replicas His96 NE2, Glu106 OE1 and Thr199 OG1 in 500/500 frames, plus the waters; Glu106 bidentate in
    rep1 and rep2 (OE1 1.81 ± 0.05, OE2 1.85 ± 0.06 and 1.84 ± 0.06 Å) and monodentate in rep3 (OE1
    1.80 ± 0.04, OE2 3.33 ± 0.10); Zn-OG1(Thr199) 2.07-2.11 ± 0.10-0.12. They are **6 N/O donors** in all
    three (His96 + 2 O of Glu106 + Thr199 + 2 waters, or His96 + Glu106 + Thr199 + 3 waters): the same
    replacement as without the water. **When:** in the equilibration restarts (`eq_rep*.dat`; heat, eq1-eq5)
    His94 leaves in eq2 (rep2, rep3) or eq3 (rep1) and His119 in eq4 (rep1, rep3) or eq5 (rep2), with
    restraints from 2 to 0 kcal/mol/Å² on the solute. The water carries no restraint (`restraintmask=
    '!:WAT,Na+,Cl-'` in eq1-eq4) and **moves away before His94 or in the same restart in all three**: in eq2
    in rep1 (6.4 Å; His94 leaves in eq3), rep2 (4.3; it comes back to 1.85 in eq4) and rep3 (3.07 in eq2 and 3.35 in
    eq3, it comes back to 2.08 in eq4); in rep3 His119 is already at 2.65/2.87 Å in eq2/eq3. **Reading [VERIF for
    this preparation, n = 1 system, 3 replicas]:** with the 12-6 ion and the site His with ff14SB
    charges, **starting with the site water without a restraint is not enough** to preserve the His₃-Zn-OH₂ site:
    in production there are 2-3 waters in the first shell and the His do not come back. The control did not keep the site
    with its water during the equilibration, so the hypothesis «the site started without its water» is not
    entirely ruled out; what is ruled out is that putting it there is enough.
    **Since F383 (2026-11-24)** the O of the `--keep-waters` waters is restrained with the solute in
    mini/heat/eq1-eq4, so this control A ran with the previous protocol: it still has to be re-run with
    the water restrained to separate the two readings, with `--ntwprt off` (the crystal water ends up
    after the salt, outside the `--ntwprt auto` cutoff).
    [HIPO] What is left is the non-bonded model (12-6, point +2 charge, no directionality), which lets
    the second-shell O (Glu106, Thr199) and more waters in, up to 6 neighbours: that is what the bonded
    model (ZAFF centre 6) should avoid, and that is why B is still needed. Zn-O distances of 1.80 Å
    are short for a carboxylate and have no experimental comparison here.
  - **4AZU with MCPB: the QM contraction holds up in the MD, much smaller than with 12-6.**
    `md_metales/metal_s_4AZU_cu_mcpb_f185.log` (the queue's measurement measured nothing: **F185**, and the
    metal reached `complex.pdb` without an element: **F186**; re-measured on 2026-11-16 on CPU with the fixed
    version, `metal_4azu_mcpb_f185.sh`, rc = 0). Comparison with the crystal (`metalc` from the mmCIF), the
    optimised QM model (`s_4AZU_cu_mcpb/mcpb/psi4/opt/opt_res.json` against `SITE_small.pdb`), the
    Seminario r₀ from the frcmod (`SITE_mcpbpy.frcmod`) and the 12-6 (`s_4AZU_cu`, above):

    | pair | crystal | QM opt | r₀ | MD MCPB (rep1/2/3) | MD 12-6 |
    |---|---|---|---|---|---|
    | Cu-ND1 His46 | 2.00 | 1.939 | 1.9388 | 1.95 ± 0.05 / 1.95 ± 0.06 / 1.95 ± 0.06 | 1.85-1.86 ± 0.05 |
    | Cu-SG Cys112 | 2.27 | 2.121 | 2.1205 | 2.15 ± 0.05 (all three) | 1.82-1.83 ± 0.03 |
    | Cu-ND1 His117 | 2.11 | 1.941 | 1.9406 | 1.96 ± 0.05 / 1.95 ± 0.06 / 1.96 ± 0.05 | 1.85-1.86 ± 0.05 |

    Weak non-bonded ligands (`analysis/metal/debiles_rep*.dat`; chain A crystal measured with
    gemmi on `4AZU.cif`): Cu-SD(Met121) 3.44 ± 0.39 / 3.56 ± 0.44 / 3.46 ± 0.40 Å (crystal 3.18;
    range 2.51-6.15) and Cu-O(Gly45) 3.14 ± 0.32 / 3.14 ± 0.30 / 3.12 ± 0.31 (crystal 2.84). In the
    equilibration (`eq_rep*.dat`) the three bonded distances stay between 1.90 and 2.23 Å in all the
    restarts. Backbone: RMSD 0.92-1.00 Å (`analysis/RESUMEN.md`). The probe leaves (ligand RMSD
    up to 52 Å), as in the other systems. **Reading [VERIF], n = 1 system, 3 replicas:** the MD
    reproduces the QM model, not the crystal: the means come out 0.01-0.03 Å above the r₀ and the QM, and
    0.12 (Cys112) and 0.15-0.16 Å (His117) **below the crystal**; the 0.05 Å of His46 cannot be read
    as a difference (4AZU is 1.9 Å and the mmCIF carries no coordinate ESU). Against the 12-6 the error in
    Cu-S drops from 0.45 to 0.12 Å and in Cu-N(His117) from 0.25-0.26 to 0.15-0.16. The contraction comes from the
    QM model (Cu(II) doublet, `SITE.in: smmodel_spin 2`; it has neither Met121 nor Gly45, the two weak
    axial ligands, noted when queueing it):
    [HIPO] adding them to the QM model or a different level of theory could bring Cu-S closer to the
    crystal; it was not tested. Met121 and Gly45 move ~0.3 Å away on average and fluctuate (SD 0.3-0.4).
  - **B, 1CA2 with ZAFF centre 6 (`s_1CA2_zn_zaff_f180`, `P9z_11b`): stable in 3/3 replicas and with no
    extra waters in the first shell.** The Zn-ligand distances cannot dissociate by construction
    (they are bonds), so their staying close to r₀ is not a result; what is informative is what follows
    the table. `md_metales/s_1CA2_zn_zaff_f180/analysis/metal/resumen.txt` (n = 2500 frames per replica,
    stride 5, 3 × 50 ns). Crystal: `metalc` pairs from `1CA2.cif` (2.0 Å resolution, no ESU in the
    mmCIF). r₀ from `ZAFF.frcmod`; types from `ZAFF.prep`: the NE2 of HD4 is N5, that of HD5 is N6, the ND1 of
    HE2 is N7 and the O of WT1 is O1. The residue assignment is given by the centre table of AMBER's tutorial 20
    (https://ambermd.org/tutorials/advanced/tutorial20/ZAFF.php, image `ZAFF_table.png`, centre
    6): «HD4/N5 (HID94); HD5/N6 (HID96); HE2/N7 (HIE119); WT1/O1 (HOH263)». It is the one the
    system has (resinfo: HD4 = :91 = His94, HD5 = :93 = His96, HE2 = :116 = His119). The paper (Peters et
    al. 2010, PMC2941202) does not carry it in the text.

    | pair | crystal | r₀ ZAFF | MD rep1 / rep2 / rep3 | MD 12-6 with water (A) |
    |---|---|---|---|---|
    | Zn-NE2 His94 | 2.00 | 1.978 | 1.96 ± 0.06 (all three) | 4.27-5.20 |
    | Zn-NE2 His96 | 2.10 | 1.982 | 1.95 ± 0.06 (all three) | 2.13-2.15 |
    | Zn-ND1 His119 | 1.91 | 1.984 | 1.98 ± 0.05 / 1.98 ± 0.06 / 1.99 ± 0.06 | 4.16-4.25 |
    | Zn-O WT1 (HOH 263) | 2.09 | 2.112 | 1.94 ± 0.09 / 1.93 ± 0.09 / 1.94 ± 0.09 | 32.9 (it leaves) / 1.89 / 1.97 |

    Range over the whole production: 1.61-2.28 Å in the four pairs; in the equilibration (`eq_rep*.dat`, heat
    to eq5) the maximum is 2.12 Å. **The non-trivial part:** `watershell` (`aguas_zn_rep*.dat`, `:WAT`, 26835
    atoms in the mask, the trajectory carries the solvent) gives **0 waters at ≤ 2.4 Å from the Zn in the 2500
    frames** of each replica, besides the WT1; stable backbone, RMSD 0.89 ± 0.08 / 0.90 ± 0.09 /
    0.87 ± 0.08 Å (`analysis/RESUMEN.md`); and the complete run on pmemd.cuda without errors (F180).
    **Second shell, H bond and angles** (measured on 2026-11-17, `zn_ocupa_zaff.sh`, rc = 0;
    `analysis/metal/ocupacion/resumen_zaff.txt`; 500 frames per replica, stride 25; crystal measured with
    gemmi on `1CA2.cif`, author numbering). Same criterion as control A (heavy atoms at
    ≤ 3.0 Å from the Zn):
    - In the 500 frames of the three replicas, the only donors at ≤ 3.0 Å are the four from ZAFF
      (NE2 His94, NE2 His96, ND1 His119, O WT1). The rest are C from the His rings. Glu106 OE1 comes in
      in 2, 1 and 0 of 500 frames. Water at ≤ 3.0 Å: mean 0.01 / 0.00 / 0.00 (maximum 1).
    - Zn-second shell distances, rep1 / rep2 / rep3:

      | pair | crystal | MD |
      |---|---|---|
      | Zn-OE1 Glu106 | 4.06 | 3.69 ± 0.26 / 3.72 ± 0.25 / 3.67 ± 0.23 |
      | Zn-OE2 Glu106 | 5.46 | 5.41 ± 0.27 / 5.40 ± 0.27 / 5.37 ± 0.26 |
      | Zn-OG1 Thr199 | 3.83 | 4.11 ± 0.20 / 4.14 ± 0.23 / 4.13 ± 0.21 |

      In A those O were ligands: OE1 1.80-1.81 and OG1 2.07-2.11 Å.
    - **H bond WT1 → Thr199 OG1:** O-O 2.74 ± 0.13 / 2.75 ± 0.14 / 2.74 ± 0.14 Å (crystal 2.78),
      ≤ 3.0 Å in 95.6 / 95.0 / 94.6 % of the frames. cpptraj's `hbond` with its default
      criteria (3.0 Å, 135°) gives it in 50.2 + 36.4 / 48.0 + 39.0 / 48.4 + 41.2 % of the frames
      (donated by H1 + H2), with a mean angle of 161-163°. The catalytic WT1-Thr199 network is preserved.
    - **L-Zn-L angles** (°), MD rep1 / rep2 / rep3 (SD 3.5-6.1), against the crystal and θ₀ from
      `ZAFF.frcmod`:

      | angle | crystal | θ₀ ZAFF | MD |
      |---|---|---|---|
      | His94-Zn-His96 | 107.5 | 109.6 | 107.7 / 107.1 / 106.9 |
      | His94-Zn-His119 | 113.5 | 123.2 | 120.2 / 120.3 / 120.7 |
      | His94-Zn-O | 107.9 | 100.4 | 104.9 / 104.7 / 103.7 |
      | His96-Zn-His119 | 101.6 | 113.5 | 109.0 / 109.4 / 109.6 |
      | His96-Zn-O | 113.5 | 109.5 | 113.9 / 113.4 / 114.1 |
      | His119-Zn-O | 112.7 | 98.2 | 100.6 / 101.3 / 101.3 |

      The geometry is tetrahedral and lies between the θ₀ (angles of ZAFF's QM model) and the crystal, closer
      to the θ₀ where the two differ. The largest differences from the crystal are His119-Zn-O
      (−11 to −12°), His96-Zn-His119 (+8°) and His94-Zn-His119 (+7°), the same in the three replicas. With
      2.0 Å resolution and no ESU, there is no crystal uncertainty to say whether they are significant.
    The probe leaves, as in the other systems: the site ends up practically
    apo. H-O-H angle of the WT1 (`wt1_hoh_rep*.dat`, F180): 101.98 ± 3.66 / 102.10 ± 3.68 / 102.01 ±
    3.80° (range 87.6-114.3), against θ₀ 104.52 (`HW-O1-HW`, k 100). The two HW-O1-ZN have θ₀ 125.35
    (`ZAFF.frcmod`): with the H-O-H they add up to ~355°, so the three angles compete and the closing to ~102° is
    probably that conflict. This flexible degree of freedom has no validated reference (neither TIP3P
    nor ZAFF uses it that way).
    **Reading [VERIF], n = 1 system, 3 replicas:** with ZAFF's bonded package the site stays
    tetrahedral, neither waters nor Glu106/Thr199 come into the first shell and the crystal's
    WT1-Thr199 H bond is preserved; with 12-6 it does not hold, with or without the initial water
    (A and `s_1CA2_zn_f114`). **With these data it cannot be separated which part of the package decides it.** A and B
    differ in: the Zn-L bonds and angles (in B dissociation is impossible), the Zn charge (+0.692
    against the +2 of the 12-6, much less attraction on Glu106 and the waters), the charges of the His, the
    WT1 restraint in the equilibration (the water of A does not have it), and the flexible WT1 without SETTLE. To
    separate it one would need, for example, 12-6 with the water restrained in eq1-eq4, or ZAFF's charges
    without the bonds. It is a **positive control of the protocol with a bonded site** (stability and
    solvation of the site), not of the coordination chemistry, and not independent: ZAFF 6 was
    parameterised on 1CA2 itself. The water was put in as H₂O (centre 6) by design, so that A and B
    have the same species; at pH 7.4 the OH⁻ (centre 7) could be the dominant species, with no citation here.
    **Nothing can be read against the crystal:** the distances follow the r₀, as expected from a rigid
    spring with the QM's r₀, and the differences from the crystal (His96 −0.15, Zn-O −0.15 Å) cannot be
    interpreted with 2.0 Å resolution and no ESU; Peters et al. 2010 give for Zn-O in the PDB 2.19 ±
    0.22 Å. Zn-O comes out 0.17 Å below its r₀ (and Zn-N of His94/His96 0.02-0.03 Å below); **the cause
    is not determined**. It is not the Zn-O attraction, because it is a 1-2 pair excluded from the non-bonded
    ones: it would have to be other terms (N-Zn-O1 and HW-O1-ZN angles, 1-4, WT1 H bonds), and that
    would call for an energy decomposition.

Along the way **F120** turned up: `analyze` stripped the crystal metal that `ntwprt` leaves in the
trajectory and aborted on 1CLL and 1CA2.

### 12.17 Literature validation: integrator physics (P1) and n/g table on a real system (P3) — the lab server, 2026-11-13

**P1: NVE, ensemble and HMR** (Braun et al., LiveCoMS 1:5957, 2019; Merz and Shirts, PLoS One
13:e0202764, 2018; Merz et al., JOSS 2022, `physical_validation` 1.0.5; Hopkins et al., JCTC
11:1864, 2015). 1CRN + ethanol system assembled by mdprep without and with `--hmr` (≈ 21,600 degrees of
freedom), pmemd.cuda 26 SPFP, mdprep's `.in` files (cut 9 Å, SHAKE with the default tol, Langevin
γ = 2 ps⁻¹, MC 1 bar). One run per condition except where stated. Data and scripts:
`$MDPREP_VALIDATION_BASE/validacion_20261111/fisica_integrador/RESUMEN.txt`,
`tools/validation/physics_integrator/`.

| measurement | without HMR (from 2 fs) | with HMR (from 4 fs) |
|---|---|---|
| NVE 100 ps: sd of Etot without trend, kcal/mol | 0.333 / 0.399 / 0.819 at 0.5 / 1 / 2 fs | 0.383 / 0.791 / 3.137 at 1 / 2 / 4 fs |
| log-log exponent of sd vs dt (expected 2; n = 3 dt) | 0.65 ± 0.22 | 1.52 ± 0.27 (4→2 fs: ratio 3.97, i.e. dt²; 2→1 fs: 2.06) |
| NVE drift, kcal/mol/ns (corrected SE) | −2.2 ± 1.2; −12.2 ± 1.4; +12.5 ± 1.0 (DPFP 2 fs: +14.8 ± 1.2) | −51.2 ± 0.8; −55.6 ± 1.1; −88.9 ± 4.0 |
| ⟨T⟩ of the NVE, K | 298.0-299.9 | 308.1 / 306.2 / 301.1 |
| `ensemble.check` NVT T1/T2 (deviations from the analytical slope) | 0.55 (NPT: 1.47) | 2.58 |
| strict K-S of the kinetic energy, p (T1, T2) | 0.11; 0.75 (NPT 0.54; 0.49) | 3.6e-4; 2.3e-5 (⟨T⟩ 300.20 with T0 = 300) |
| ⟨EPtot⟩ NVT 300 K, 10 ns (−1 ns; error from 10 blocks) | −34,391.6 ± 1.0 | −34,100.3 ± 1.3 |

Reading, without going beyond what the data allow:

1. **The exponent < 2 does not show a broken integrator.** With HMR, between 2 and 4 fs the fluctuation
   scales exactly with dt² (ratio 3.97); what departs is the small-dt end, where the
   fluctuation stops dropping. A floor that does not depend on dt explains the two series: fitting
   sd² = σ0² + a²·dt⁴ at 1 and 2 fs without HMR gives σ0 ≈ 0.35 kcal/mol and the prediction at 0.5 fs is 0.36
   against 0.33 measured (1 degree of freedom: plausible, not demonstrated). Candidates for the floor: the
   SHAKE tolerance, the unsmoothed 9 Å cutoff and the pair list, `nscm`, and the SPFP
   precision. The DPFP control at 2 fs (0.855 against 0.819) does **not** rule out SPFP: at 2 fs the floor is ~19 %
   of the variance, and if it all came from SPFP the DPFP would give ≈ 0.74; with one 100 ps run per
   condition that cannot be distinguished. P9 is needed (below).
2. **HMR + 4 fs with this Langevin samples a displaced configurational ensemble**, equivalent to
   some +7 K: ⟨EPtot⟩ +291 ± 2 kcal/mol over without HMR at 2 fs, and with the dEP/dT slope of the NVT
   without HMR at T1/T2 (40.4 kcal/mol/K) that is ~+7.2 K. Using the slope without HMR is correct: HMR does not
   change the exact configurational ensemble, so the whole difference is discretisation error.
   It is consistent with the NVE at 1-2 fs that starts from that state and gives 306-308 K (a split of 291
   kcal/mol between the kinetic and potential heat capacities gives ~+4.7 K: same order, not quantitative),
   with the `ensemble.check` of 2.58 deviations and the kinetic ⟨T⟩ 5.5 deviations above, and with the NPT
   production of 3 × 20 ns (EPtot +266 kcal/mol, density 1.0088 against 1.0112 g/cm³, T 300.22 against
   300.04 K). The protein observables cannot be distinguished with n = 3 replicas (Cα RMSD, Rg,
   LIG-protein energy, LIG-protein distance: Welch p ≥ 0.26; per-residue RMSF r = 0.984). **HMR
   cannot be separated from dt** with these data: there is no HMR at 2 fs.
3. **The drift of the NVE with HMR** (−51 to −89 kcal/mol/ns, almost independent of dt and absent without
   HMR) remains unexplained; it points to something outside the integrator (SHAKE with heavy H, precision).

**P9, ready in the lab server's GPU queue** (`cola_gpu/pendientes/P9_fisica_dt_hmr.sh`, after P6/P7;
design reviewed by the scientific reviewer): NVE without HMR at 0.5/1/2 fs changing one factor at a time
(A0 DPFP; A1 DPFP + tol 1e-7; A2 A1 + `dsum_tol` 1e-7; A3 A1 + `fswitch` 7; A4 A1 + `nscm`=0),
NVE with HMR DPFP + tol 1e-7 at 1 and 2 fs (for the drift), and NVT 10 ns at 300 K with HMR at 2 fs, without
HMR at 1 fs and HMR at 4 fs with `ischeme=1` (if pmemd.cuda does not accept it, that run fails loudly).
It leaves `RESUMEN_P9.txt` (`p9_analisis.py`). Until it is in hand, **no change of default**: the bias of
~+7 K is a measured characteristic of `--hmr` at 4 fs, n = 1 system.

**P9: result (the lab server's GPU queue, 14/11 from 12:47 to 16:54, rc = 0; harvested on 2026-11-16).** Data:
`$MDPREP_VALIDATION_BASE/validacion_20261111/fisica_integrador/{RESUMEN_P9.txt,p9/,p9_bloques.txt}`; scripts
`tools/validation/physics_integrator/{P9_fisica_dt_hmr.sh,p9_analisis.py,p9_bloques.py}` (the
last one adds the sd_det error with 4 blocks of 25 ps and the stationarity of the NVT). **One
run per condition**: the sd_det error is the SE between 4 blocks of the same run (n = 4, 3
degrees of freedom) and that of ⟨EPtot⟩ the larger of 10 and 20 blocks (n = 9000 frames after discarding
1 ns); there are no replicas. Reviewed by `revisor-cientifico` on 2026-11-16 (its corrections are
applied below).

*A. The floor of the NVE (without HMR, sd_det of Etot in 4 blocks of 25 ps, kcal/mol, ± SE):*

| variant | 0.5 fs | 1 fs | 2 fs | ratio 1/0.5 and 2/1 fs (dt² would give 4) | exponent |
|---|---|---|---|---|---|
| P1 (SPFP, tol 1e-5) | 0.321 ± 0.015 | 0.385 ± 0.009 | 0.815 ± 0.017 | 1.20; 2.12 | 0.67 |
| A0 DPFP | 0.321 ± 0.010 | 0.406 ± 0.013 | 0.852 ± 0.002 | 1.27; 2.10 | 0.71 |
| A1 DPFP + tol 1e-7 | 0.324 ± 0.006 | 0.370 ± 0.007 | 0.831 ± 0.009 | 1.14; 2.24 | 0.68 |
| A2 A1 + `dsum_tol` 1e-7 | 0.270 ± 0.015 | 0.315 ± 0.011 | 0.803 ± 0.015 | 1.17; 2.55 | 0.79 |
| A3 A1 + `fswitch` 7 | 0.326 ± 0.007 | 0.374 ± 0.008 | 0.828 ± 0.015 | 1.15; 2.22 | 0.67 |
| A4 A1 + `nscm`=0 | 0.334 ± 0.015 | 0.374 ± 0.008 | 0.839 ± 0.013 | 1.12; 2.24 | 0.66 |

(The sd of the whole 100 ps, the one in `RESUMEN_P9.txt`, is 0.00-0.02 higher: the floor is not a slow
drift, it is inside each 25 ps block.)

- **[VERIF] The floor is not moved by the precision, the SHAKE tolerance, the unsmoothed vdW cutoff
  or `nscm`:** SPFP and DPFP give the same (0.321 and 0.321 at 0.5 fs), tol 1e-7 does not lower it (0.324),
  nor does `fswitch` (0.326) and nor does `nscm`=0 (0.334). The only factor that moves it is `dsum_tol` 1e-7:
  0.270 ± 0.015 against 0.324 ± 0.006 at 0.5 fs (difference 0.054 ± 0.016, ~3 SE; with an SE from 4 blocks
  of a single run and among 15 comparisons, it is an indication, not proof). Note that `dsum_tol` 1e-7 raises
  the Ewald coefficient from 0.30768 to 0.38595 Å⁻¹ with the same 56³ grid and order 4
  (`nve_A1/A2_0.001.out`): it lowers the direct-sum error and raises the reciprocal one at the same time. With
  sd² = σ0² + a²·dt⁴ fitted at 1 and 2 fs, σ0 ≈ 0.32 kcal/mol in A1 and ≈ 0.25 in A2; the prediction at
  0.5 fs (0.320 and 0.256) agrees with what was measured (0.324 ± 0.006 and 0.270 ± 0.015).
- **What the source says.** Merz and Shirts 2018 (sections «Integrator validation» and «Discontinuities in
  potential and forces») expect the RMSD of the constant of motion to be proportional to dt²,
  list as causes of its not converging «discontinuities in the potential or the forces, imprecisions
  in constraints, or a wrong integration algorithm», and in their Lennard-Jones example (GROMACS, double
  precision) show that the «simple» cutoff does not depend on dt, the «shift» stops converging at ¼ fs and only
  the «switch» converges down to ⅛ fs: «the error due to the cutoff treatment is of the order of magnitude
  of the RMSD at which the convergence starts failing». Braun et al. 2019 (§4.6.1): «All
  Verlet-equivalent integrators exhibit energy fluctuations which decrease with the square of the
  timestep». Neither of the two says how much floor is acceptable.
- **Reading.** [VERIF] Above 1 fs the fluctuation grows as it should (2→4 fs with HMR:
  ratio 3.99, P1). [HIPO] The floor comes from the treatment of the potential or from the constraints, not from the
  precision or from SHAKE with tol 1e-5: it is an inference by elimination. From the response to `dsum_tol`, one
  part would be the truncation of the Ewald direct sum at 9 Å (a discontinuity of the energy at the
  cutoff, the cause that Merz and Shirts show). The rest (~0.25 kcal/mol with `dsum_tol` 1e-7) remains
  unattributed; these were not tested: the PME grid and order, `netfrc` = 1 (it removes the net force from the
  reciprocal part, so the forces stop being exactly the gradient of the energy), `skinnb` = 1.0
  of mdprep's `.in` files and the pair list, and SETTLE on the 3319 waters (it falls under Merz and Shirts's
  «imprecisions in constraints»; the SHAKE tol does not touch it). For production it is not a defect: at
  2 fs the dt² term is already ~85 % of the variance (A1: 1 − 0.32²/0.831²).
- **The drift of the NVE with HMR (−51/−56 kcal/mol/ns in P1) drops with DPFP + tol 1e-7** to +0.05 at 1 fs
  and −9.5 at 2 fs (series H; without HMR, A1: +2.6 and +4.8). [VERIF] that the combination lowers it (at 2 fs it does not
  disappear); which of the two factors it is was not separated, because H changes both at once. Without HMR, going
  from SPFP to DPFP with the same tol does not change the drift (P1 −12.2/+12.5 against A0 −8.5/+14.8 at 1/2 fs).
  They are 100 ps per run and the P9 drift carries no error; the P1 one had an SE of ~1 kcal/mol/ns.

*B. HMR against dt (NVT 300 K, Langevin γ = 2 ps⁻¹, 10 ns, discards 1 ns; the equivalent temperature
uses the dEP/dT = 40.4 kcal/mol/K slope from P1, with no error of its own).* **Box confounder (scientific
review):** each NVT starts from the `md.rst` of its system's NPT production, and the boxes are not
the same: with HMR `Box X = 51.856` Å and without HMR 51.757 (the `.out` files), i.e. V = 107,343 against 106,730 Å³
(truncated octahedron, ΔV = +613 Å³, +0.57 %). That is why the comparisons **within the same box** are
the clean ones, and those of HMR against without HMR carry a shift that can only be estimated.

| run | box | kinetic ⟨T⟩, K | ⟨EPtot⟩, kcal/mol |
|---|---|---|---|
| without HMR, 1 fs | without HMR | 300.02 | −34,447.5 ± 1.4 |
| without HMR, 2 fs (P1) | without HMR | 300.05 | −34,391.6 ± 1.0 |
| HMR, 2 fs | with HMR | 300.01 | −34,354.1 ± 1.6 |
| HMR, 4 fs (P1; the `--hmr` default) | with HMR | 300.20 | −34,100.3 ± 1.3 |
| HMR, 4 fs, `ischeme=1` | with HMR | **291.39** | −34,430.9 ± 1.6 |

The halves of each run (1-5.5 and 5.5-10 ns) differ by between −4.7 and +2.8 kcal/mol, small compared with
the differences that follow (`p9_bloques.txt`).

- **[VERIF] Differences within the same box (error in quadrature):** without HMR, from 1 to 2 fs,
  **+55.9 ± 1.7** kcal/mol (~+1.4 K); with HMR, from 2 to 4 fs, **+253.8 ± 2.0** (~+6.3 K); with HMR at 4 fs,
  `ischeme=1` against the default scheme, **−330.6 ± 2.0** (~−8.2 K). The default Langevin scheme
  has a configurational bias that grows with dt, with and without HMR, and at 4 fs it is large.
- **[HIPO] Correction for the box.** The slope of ⟨EPtot⟩ against V by regression on P1's NPT without HMR
  (`ens/ens_sin_hmr_NPT_T1.out`, n = 10,000 frames, one run, no error) is 0.0697
  kcal/mol/Å³; with ΔV = +613 Å³ it gives ~+43 kcal/mol (~+1.1 K) in favour of the box with HMR, from the
  volume alone. It is a regression of fluctuations, not the derivative at fixed T, so the correction is
  approximate (order ±1 K). With it: HMR at 2 fs against without HMR at 2 fs, +37.5 raw → **≈ −5, i.e. ≈ 0**;
  HMR at 4 fs with `ischeme=1` against without HMR at 1 fs, +16.6 raw → **≈ −26 (≈ −0.6 K), ≈ 0 within
  ~1 K**; P1's +291 (HMR 4 fs against without HMR 2 fs, ~+7.2 K) carries the same confounder and comes out at
  ~+249 (~+6.2 K). The qualitative picture does not change: **the shift comes from the 4 fs step with the default
  Langevin, not from the mass redistribution** (at equal dt, HMR cannot be distinguished from without HMR after
  correcting for the box; with holonomic constraints the configurational distribution depends somewhat on the
  masses even as dt → 0, an effect that is not resolved here).
- **Accompanying datum [VERIF]:** P1's NPT production with `--hmr` comes out less dense in the three
  replicas: mean VOLUME 107,160 / 107,172 / 107,150 Å³ against 106,893 / 106,915 / 106,898 without HMR
  (`{con,sin}_hmr/rep*/md.out`, «A V E R A G E S» block; −0.24 % in density, 1.0088 against 1.0112
  g/cm³), consistent with a configurationally hotter ensemble. n = 1 system.
- [HIPO] If the bias of the default scheme scaled as dt² (two points per series), the 1 fs reference
  would still be ~+19 kcal/mol (~+0.5 K) above the dt → 0 limit.
- **`ischeme=1` did act [VERIF]:** pmemd.cuda accepted it without printing it in «CONTROL DATA»; that it acted is seen
  in the result (−330.6 against the default scheme at the same dt and in the same box) and in the code
  (`runmd.F90`, `cuda/kForcesUpdate.cu: kUpdateMiddle`). It is what its source promises: Zhang et al.,
  J. Phys. Chem. A 123:6056, 2019 (doi:10.1021/acs.jpca.9b02771) present the «middle» scheme for
  «efficient and accurate configurational sampling» with holonomic constraints.
- **The kinetic ⟨T⟩ of 291.4 K with `ischeme=1` [HIPO, compatible with what is expected; not verified in
  this system].** Review of the pmemd 26 code (scientific reviewer): the printed kinetic energy
  is `0.125·c_ave·Σm(v+v')²` (`kPMECalculateKineticEnergy_kernel`), the leapfrog-type average between
  successive velocities, with `c_ave = 1 + γ·dt/2` (`runmd.F90`), the correction of the default scheme,
  which is applied in the same way with `ischeme=1`. It is an estimator designed for the other scheme. Braun et al. 2019
  (§4.6.1, citing Fass et al., Entropy 20:318, 2018, doi:10.3390/e20050318) say that «some
  stochastic integration schemes achieve preservation of part of the full phase-space (i.e.
  configurations or velocities are preserved) via cancellation of error». The cheap test is
  `ischeme=1` at 1-2 fs: the printed ⟨T⟩ would have to come closer to 300 K. Until then, that run is
  of no use as a kinetic thermometer and ⟨EPtot⟩ is the comparison that counts.
  - **TEST DONE (2026-11-19, the lab server, `$MDPREP_VALIDATION_BASE/ischeme_20261118/`): the hypothesis does NOT hold
    as it stands.** Same system and recipe as P9 (1CRN + ethanol, box without HMR, NVT 300 K, `ntt=3`,
    `gamma_ln=2.0`, `ig=7101`), `pmemd.cuda` SPFP from `~/amber26`, 5 ns per condition, discarding
    1 ns → **n = 4000 frames, 1 run per condition** (SE between 10 blocks of 400 ps):

    | condition | kinetic ⟨T⟩ (K) | SE (K) | ⟨EPtot⟩ (kcal/mol) |
    |---|---|---|---|
    | 1 fs, default scheme | 299.98 | 0.04 | −34,446.1 (2.0) |
    | 1 fs, `ischeme=1` | **299.42** | 0.04 | −34,470.6 (2.1) |
    | 2 fs, default scheme | 300.04 | 0.04 | −34,393.0 (1.7) |
    | 2 fs, `ischeme=1` | **297.76** | 0.06 | −34,467.0 (1.7) |

    Control: the 1 fs default reproduces the P9 run (300.02 K). If the 291.4 were an artefact
    of the estimator, `ischeme=1` would give a low T **also** at a short step; it gives 299.4 and 297.8, so
    **the 291.4 K of P9 is real, from the 4 fs step, not a pure reporting artefact**. What is
    ruled out is a **constant, dt-independent** artefact: the drop with `ischeme=1` grows with
    the step (−0.56 K at 1 fs, −2.28 at 2 fs, −8.8 at 4 fs with HMR). With 3 points it cannot be said that
    it is quadratic, nor can «an estimator with an error that grows with dt» be separated from «a genuinely
    different kinetic T». **What reinforces the rest of §12.17:** ⟨EPtot⟩ with `ischeme=1` is almost independent
    of the step (−34,470.6 against −34,467.0; they differ by 3.6 with SE ≈ 2.7 in quadrature), whereas the
    default scheme at 2 fs comes out **+74 kcal/mol** above its counterpart, and at 1 fs +24.5 (≈ 8 SE): the
    configurational bias of the default Langevin grows with dt. It still holds that the printed ⟨T⟩ is not
    a thermometer with `ischeme=1` and that ⟨EPtot⟩ is the comparison that counts. **New [HIPO], not
    verified:** since the estimator averages v and v′ and with `ischeme=1` v′ falls in another phase of the step
    («middle» scheme), the bias of the printed EKtot would grow with dt; the direct test would be to save
    velocities and recompute T. **Limits:** n = 1 system and 1 run per condition, no replicas;
    5 ns and not 10; 1 and 2 fs without HMR, not HMR at 4 fs. **`--hmr` is not a default: it is asked for explicitly**,
    so none of this affects anyone who does not use it, and **no default was changed**.
- **What Hopkins et al. 2015 says** (JCTC 11:1864, doi:10.1021/ct5010406; abstract on PubMed): HMR allows
  the step to be raised «by up to a factor of 2», they study how it does so «without significantly increasing
  discretization error», and with the fast HMR trajectories (the PMF, at 4 fs) they observe no «significant
  difference in kinetics or thermodynamics» in their observables (peptide, lysozyme, pKa by constant
  pH, PMF of a dihedral). They do not measure ⟨EPtot⟩ of the whole system. P1 did not distinguish the
  protein observables with n = 3 replicas either; what P9 resolves is a global energy with an error of
  ~2 kcal/mol, much more sensitive. Braun et al. 2019 (§4.6.4) warn that too large a step
  «can lead to subtle changes to the ensemble being simulated», «especially in stochastic simulations
  or those coupled to thermostats or barostats».
- **What it would imply (without changing defaults; project decision).** The `--hmr` default (4 fs, default
  Langevin) samples, in this system, a configurational distribution some +6 K hotter than
  2 fs without HMR (the default without `--hmr`, which is itself ~+1.4 K above 1 fs), and the NPT comes out 0.24 %
  less dense. `ischeme=1` removes that shift at the same dt and the same per-step cost (≈ 0 within
  ~1 K against 1 fs without HMR). Before proposing it as an option, what P9 did not test has to be tested: NPT with
  the production's MC barostat (P9 is NVT), the kinetic temperature it prints (at 1-2 fs), the
  density, more than one system and replicas, and repeating the HMR against without-HMR comparison from the same
  box. n = 1 system (1CRN + ethanol, ~21,600 degrees of freedom). The metal controls of §12.16
  ran with `--hmr` at 4 fs: it does not change the 12-6 against MCPB comparison, which uses the same protocol.

**P3: assembly table and n/g per observable on a real system.** `analyze`, `env`, `methods` and
`bundle` from the branch on a copy of `3ZDN_RR_loopv2_m1` (3 × 50 ns, stride 5, 2500 frames per
replica) on the lab server: all four rc = 0; `ARMADO.json`/`ARMADO.md` and `METODOS.es.md` (18 paragraphs, 26
references), a bundle of 209 files (48.2 MB) with `coordenadas_finales/rep{1,2,3}/md.005.rst`. The
numbers of the per-observable table **were not reasonable as they were presented**: the backbone
RMSD gave n/g = 25.4 / 26.2 / 23.0 per replica, but the block curve did not flatten in
any slow observable and pymbar gives a g 4-6 times larger (n/g 6.6 / 4.6 / 3.8). That is **F139**: now
those cells come out as `≥g` and `≤n/g` and `methods` declares it; the plateau criterion is our own and its
error rates are in F139. With the final criterion all the 3ZDN cells come out as a bound,
the %NAC too (0.51 % ± 0.10, n = 3; g ≈ 2 against pymbar ≈ 1.1, a conservative bound), whose error
within a replica (~0.2 points) nevertheless agrees with the spread between replicas (SD 0.17). Copy and outputs in
`$MDPREP_VALIDATION_BASE/cosecha_20261113/`; the original was not touched.

### 12.18 Literature validation: MM/GBSA ranking (P6) and NMR observables (P7) — the lab server, 2026-11-13/14

Both runs finished with `rc=0` in all their steps (GPU queue: `P6_p38_1` 346 min, `P6_p38_2`
358 min, `P7_rmn` 1027 min; `cola_gpu/fallidos/` empty). Scripts versioned in
`tools/validation/{mmgbsa,rmn}/` (each one with its LEEME and its references).

**P6: does mdprep's MM/GBSA rank known affinities?** 12 neutral p38α ligands from OpenFF's
protein-ligand-benchmark, IC50 from a single paper and a single assay (doi:10.1021/jm101423y),
receptor from the benchmark (3FLY with the 184-185 loop modelled). Full pipeline: `all --to dock` +
`redock` (the pose with the lowest RMSD to the benchmark's reference) + MD + `analyze --analyses mmgbsa`
(igb=2, mbondi2, `saltcon` 0.150 M, one run per replica), 5 replicas × 2 ns independent, with
`--hmr` and `--am1bcc` (the lab server has no Psi4), both deviations the same for all 12. Data:
`$MDPREP_VALIDATION_BASE/validacion_20261111/mmgbsa/{RESUMEN.txt,resultados.json,analizar.out,logs/}`.

| measure | value (n = 12 ligands, 5 replicas each) |
|---|---|
| Kendall τ-b (ΔG_MMGBSA vs ΔG_exp) | **0.061**, bootstrap CI95 [−0.475; 0.574] |
| Spearman ρ | 0.077 [−0.584; 0.721] |
| Pearson r | 0.051 [−0.557; 0.579] |
| SEM of each mean (error of what is being ranked) | median **0.77 kcal/mol** (range 0.45-1.78) |
| SD across ligands of the MM/GBSA means | **2.37 kcal/mol** (−42.84 to −33.21) |
| ceiling of τ from replica noise (τ-b of the MM/GBSA ranking against itself) | bootstrap over replicas: median **0.818**, CI95 [0.636; 0.939] (10000 resamples, seed 42); halves of 2 vs 3 replicas: mean 0.545 (0.424-0.697, all 10 partitions) |
| spread between single replicas, median | 4.47 kcal/mol (range 2.16-9.78); it is not the error of the mean |
| experimental range of the set | 3.81 kcal/mol (IC50 from 1 to 594 nM); MM/GBSA is not on that scale |
| usable ligands | 12 of 12 (none discarded: all 12 poses came out at ≤ 2 Å from the reference, 0.75-1.69 Å) |

**Measured result: no detectable ranking (not conclusive with n = 12).** The CI95 of τ covers
everything from a strong anticorrelation to a strong correlation, so this test does not distinguish
"it does not rank" from "it ranks well". What is indeed measured is that **the noise between
replicas is not enough to explain the null τ**: the MM/GBSA means are resolved against each other
(median SEM 0.77 against an SD across ligands of 2.37 kcal/mol) and their ranking is reproduced
when the replicas are resampled (τ-b against itself 0.818 [0.636; 0.939]; between halves of 2 and
3 replicas, 0.42-0.70, a pessimistic bound because each half averages fewer replicas than the
real ranking). The estimator orders the 12 ligands in a stable way, but that order is not the
experimental one. The
spread between single replicas (median 4.47) is the dispersion of one replica, not the error of the
mean that is being ranked, and that is why it is not compared with the experimental range (3.81;
besides, MM/GBSA is not on that scale). Measurement made on 2026-11-14 on `resultados.json`, with no
new MD (at the request of the scientific review).
[HIPO] If the noise does not explain it, the lack of ranking points to something systematic in the
protocol or in the method, and with these data it cannot be separated which: the AM1-BCC charges, the
2 ns per replica, the docked poses (even though all 12 came out at ≤ 2 Å) or what MM/GBSA does not
include (entropy, the GB desolvation model). Reference cited in the LEEME: Hou et al., JCIM 51:69 (2011),
doi:10.1021/ci100275a, with an MM/GBSA r per system between 0.35 and 0.93 (the best ones with
GB_OBC1 = igb=2, mdprep's default); **that work does not include p38α**, so the comparison is against
the range of the method and not against the same target. **There is no published correlation figure
in the repo for MM/GBSA on this p38α set**: none is claimed.

What the data show about the dispersion (measured, from `RESUMEN.txt` and `logs/analyze_*.log`):

* The two ligands with the largest spread are **2j** (9.78 kcal/mol; SD 3.98; replicas −28.8 to
  −38.6: −30.581 / −38.580 / −28.801 / −35.901 / −32.176 in `resultados.json`) and **3fly** (8.07;
  SD 3.30; −32.4 to −40.5). The other ten are between 2.16 and 7.16.
* What distinguishes those two in the MD is not the ligand's mean RMSD (3fly 1.661 Å sits in the
  middle of the set: 2j 2.227, 3fmh 2.052, 2gg 2.001 and 2ee 1.915 are larger) but **how much it
  changes between replicas**: the between-replica error of the mean RMSD (the «±» that `analyze`
  prints) is the highest in the set for 3fly (0.360 Å) and for 2j (0.238); the other ten go from
  0.057 to 0.185. In 3fly `analyze` **only warns** that «ligando (media, A) varía un 48 % entre
  réplicas (1.185 a 3.092)» because of a single replica (rep2, mean 3.09 Å against 1.19-1.42 in the
  other four); in 2j the per-replica means go from 1.55 to 2.90 Å (maximum 4.75).
* 2j also gives the least negative ΔG_MMGBSA of the set (−33.21 kcal/mol, against −37 to −43 for the
  other eleven), with an IC50 of 40 nM.
* The quality of the initial pose does **not** explain the dispersion: 3fly started from one of the
  best poses of the set (0.897 Å to the reference, in a practical tie with 3fmh 0.899 and behind 2aa
  0.752; `mmgbsa/progreso.txt`) and 2aa, the best of the three, has a spread of 4.53.

[HIPO] The natural reading is that in those replicas the ligand rearranges or partly comes loose
from the site and the MM/GBSA average stops measuring the same state (the caveat that §5.10 already
prints). It is not verified: nobody looked frame by frame at what the ligand does, nor was the
calculation repeated discarding the stretches of high RMSD. Even so, those two odd replicas do not
change the picture: the ranking of the means is stable under resampling (see the table). What this
test does **not** allow one to conclude is that mdprep's MM/GBSA is badly implemented, nor that it
works: with n = 12 the τ against experiment is not conclusive in either direction.

**P6 v2: 5 replicas × 10 ns (the lab server, 2026-11-22/23).** The same 12 complexes, the same poses and the
same protocol with `--prod-ns 10`, to rule the 2 ns per replica out of the list of causes. The first
analysis silently reused the strips and the MM/GBSA of 2 ns (**F294**); the one that counts is the
re-analysis of 23/11 (12/12 rc=0, `analizar_10ns.sh`, summary with
`tools/validation/mmgbsa/summary_p6.py` from main 17af2f5). Data:
`$MDPREP_VALIDATION_BASE/validacion_20261111/mmgbsa/{RESUMEN.txt,logs/}`; the 2 ns material stayed in
`RESUMEN_2ns.txt` and `resultados_2ns.json` (the 2 ns strips were deleted on 23/11).

| measure (n = 12 ligands, 5 replicas) | 2 ns | 10 ns |
|---|---|---|
| Kendall τ-b | 0.061 [−0.475; 0.574] | **−0.030** [−0.567; 0.508] |
| Spearman ρ | 0.077 [−0.584; 0.721] | −0.056 [−0.686; 0.627] |
| Pearson r | 0.051 [−0.557; 0.579] | −0.076 [−0.646; 0.536] |
| spread between replicas, median | 4.47 (2.16-9.78) | 4.57 (1.49-7.20) |

Bootstrap CI95 over ligands (10000 resamples, seed 42). **Measured result: quintupling the sampling
changes nothing**; τ stays at zero with the same CI width. The 2 ns per replica leave the list of
causes of the [HIPO] above; what remain are the AM1-BCC charges, the poses and what MM/GBSA does not
include. It is still not conclusive in either direction with n = 12.

**P7: ubiquitin and GB3 against ³J(HN,Hα) and S² N-H.** 1UBQ (pH 4.7, that of the NMR samples) and
2OED (pH 7.4), built with mdprep's defaults (ff14SB/TIP3P, 10 Å octahedron, 150 mM, Langevin + MC),
3 replicas × 100 ns with `--hmr`, a frame every 10 ps. With no "protein only" mode in the CLI,
`prep_rmn.sh` builds with a filler ethanol and takes it out before tleap (see §14 and STATUS; the
mode has existed since 2026-11-16, `--no-ligand`, §6.5). Data:
`$MDPREP_VALIDATION_BASE/validacion_20261111/rmn/{RESUMEN.txt,s_1UBQ,s_2OED}`.

| observable | ubiquitin (n_res = 63) | GB3 (n_res = 49) |
|---|---|---|
| RMSD ³J, Karplus vogeli2007 (Hz) | 1.396 ± 0.025 SD, CI95 [1.333; 1.458], n = 3 replicas | 0.964 ± 0.039, CI95 [0.869; 1.060], n = 3 |
| RMSD ³J, Karplus wangbax1996 (Hz) | 1.058 ± 0.034, CI95 [0.973; 1.143] | 0.948 ± 0.024, CI95 [0.888; 1.009] |
| RMSD S² N-H, 5 ns window | 0.045 ± 0.005, CI95 [0.032; 0.059] | no experimental data (see LEEME) |
| RMSD S² N-H, whole replica | 0.063 ± 0.011, CI95 [0.036; 0.089] | — |
| static control (crystal, no MD) | 0.745 Hz with `wangbax1996_xray`; 1.020 with `vogeli2007` | 0.717 Hz with `vogeli2007` |

* **S² comes out well.** 0.045 ± 0.005 with a 5 ns window, stable across windows of 2, 5 and 10 ns
  (0.046 / 0.045 / 0.048) and somewhat worse with the whole replica (0.063). It is not global motion:
  `extraer` fits the CA in every frame (`rms first @CA&:1-70`); what the long window adds are slow
  internal motions, beyond τc. The only reference cited in the repo is Lindorff-Larsen
  2012 Fig. 1 **read off the graph** (ff99SB-ILDN, ubiquitin S² ≈ 0.045): it agrees, but it is an
  approximate reading of a figure and ff14SB is not in that paper, so it is an agreement of order of
  magnitude, not a quantitative comparison.
* **³J comes out worse than the reference, and not by a little.** 1.40 Hz (vogeli2007) and 1.06
  (wangbax1996) in ubiquitin against ≈ 0.6 Hz from Lindorff-Larsen; 0.95-0.96 in GB3 against ≈ 0.47.
  Before attributing it to the force field there are two things against that: (a) the ³J RMSD of that
  paper **combines HNHA, HNCO and HNCB** (and HACO in ubiquitin) and here only HNHA is measured, so
  it is not the same number; (b) the floor of the static control: with the φ of the 1UBQ crystal,
  Wang & Bax's X-ray coefficients give 0.745 Hz, and a free fit of A, B and C over those same 63
  pairs recovers them (6.588 / −1.408 / 1.889) with an rms of 0.744, which is the minimum attainable
  by any three-parameter Karplus on these residues (**F164**). That is: the φ convention and the
  parser are verified, and ~0.74 Hz is the static floor of this observable with these data; the MD's
  RMSD is read against that floor. Wang & Bax's «0.53 Hz» was reproduced: without Gln2, Leu73 and
  Arg74, which the SI excludes (n = 60), the free fit gives exactly 6.64 / −1.43 / 1.86, with an rms
  of 0.708 and a mean absolute error of **0.531**. In other words, their number matches the mean
  absolute error, not an rms (F164, closed).
* The error is systematic and goes in one direction: the computed ³J is **smaller** than the measured
  one in 54 of 63 ubiquitin residues (mean calc − exp = −0.99 Hz) and in 35 of 49 of GB3 (−0.50 Hz);
  looking only at the residues with J_exp ≥ 8 Hz (extended β) the mean is −1.22 and −0.86 Hz. The
  worst ones are all of that type (ILE36 4.56 vs 7.98; LEU67 7.11 vs 9.88 in ubiquitin; PHE52 6.67 vs
  9.39 in GB3).
  [HIPO] It is the pattern of a conformational average that is too wide (the MD visits φ outside the
  sheet and flattens the cosine) or of Karplus coefficients fitted on static structures not working
  equally well for a φ averaged by the dynamics; with these data the two cannot be separated. The
  φ convention is no longer a candidate (F164).
* The preparation, which is what this test could indeed audit, was verified and recorded: 1UBQ with
  GLH24 and HIP68 at pH 4.7, 4657 waters, 13 Na⁺/Cl⁻ pairs; 2OED with no reassignments, 3685 waters,
  10 pairs; no disulfide, ff14SB/TIP3P, HMR. 3 × 100 ns complete (10000 frames per replica, 5
  stretches) in both systems.

### 12.19 `analyze natcontacts` on 1UBQ — the GPU station, 2026-11-16

Trajectories from the `--no-ligand` test (1UBQ, 2 replicas × 2 ns, §F167), with
code c89bdf9.

| run | what | result |
|---|---|---|
| A | `--nc-groups 1-76 --nc-distance 4.5 --nc-resoffset 3` | rc=0. cpptraj: «ignored for residues spaced < 4 apart», N = 851. Q = 0.677 ± 0.024 and 0.686 ± 0.025 (temporal sd, per replica). Between replicas, 0.681 ± 0.004, CI95 [0.624; 0.739] (n = 2) |
| B | `--nc-groups 1-10/60-76 --nc-distance 4.5 --analyses rmsf` | rc=0. `natcontacts` added on its own, N = 111, Q = 0.741 ± 0.046 / 0.737 ± 0.049. The pairs that are lost most are L8–V70 and L8–L69 (retention 0.28-0.43) |
| C | without `--nc-distance` | rc=2, with the cutoff message |
| D | `--ref first`, no resoffset | rc=0, with the sequence-neighbour warning. N = 2681 and 2651 (different per replica), Q outside the between-replica convergence and a warning in RESUMEN.md |
| E | `--nc-groups 1-76/70-80` | rc=2: 77 is a Cl⁻ from the box |

- With a hard cutoff, the Q of the native state ends up far from 1: 0.68 in a
  stable 2 ns dynamics. That turns Q into a comparative observable, and so it was
  stated in the MANUAL.
- n = 2 replicas of 2 ns: it is a functional test, not a result.
- The first real run found a bug that the tests did not see. Git Bash's heredoc
  had turned the line continuation of the `.in` into a literal `\n`,
  and cpptraj aborted («Not all arguments handled»). It was fixed in
  f621851, and the test now requires a backslash followed by a real newline.

### 12.20 Literature validation: hydration ΔG, the three charge levels (P5) — the GPU station + the lab server, 2026-11-19

What §14.3 asked for: whether the charges that mdprep puts on a ligand give reasonable hydration free
energies with GAFF2 + TIP3P. Protocol, selection and sources in
`tools/validation/freesolv/README.md`; the batch finished on 19/11 at 10:28 with **rc=0, 76 jobs OK
and 0 failures** out of 114 (the remaining 38 are the AM1-BCC ones that the GPU station had already computed
and that the batch skips on purpose, copied with the same md5). The three sets all have the **38
molecules** of the selection, so every comparison between levels is over the **same n = 38**.

Before measuring anything there were two controls, both **OK**: methanol and N-methylacetamide with
FreeSolv's own parameters (GAFF 1 + AM1-BCC) within ≤ 0.081 kcal/mol of its computed ΔG
(criterion |Δ| ≤ 0.2 + 2·√(err² + err_FS²)), and the same methanol repeated at 500 ps/window, the
batch's production.

**Metrics against experiment** (kcal/mol; 95 % CI by bootstrap over molecules, 10000 resamples,
declared seed, **additionally perturbing each ΔG with N(0, σ_MBAR_i)**):

| set | charges | n | RMSE | MAE (MUE) | bias (MSE) | R² |
|---|---|---|---|---|---|---|
| `resp` | RESP HF/6-31G(d), the default | 38 | **1.67** [1.05; 2.33] | 1.14 [0.79; 1.57] | **+0.48** [−0.01; 1.01] | 0.92 [0.87; 0.96] |
| `abcg2` | ABCG2 (`--am1bcc`) | 38 | **1.51** [0.91; 2.15] | 0.98 [0.65; 1.40] | +0.02 [−0.43; 0.52] | 0.92 [0.79; 0.98] |
| `bcc` | classic AM1-BCC (`--am1bcc --charge-model bcc`) | 38 | **2.20** [1.10; 3.37] | 1.32 [0.87; 1.97] | +0.05 [−0.57; 0.82] | 0.83 [0.76; 0.95] |
| reference | FreeSolv calc (GAFF/AM1-BCC/TIP3P, 5 ns/window) | 38 | 1.95 [1.20; 2.68] | 1.37 [0.97; 1.85] | −0.06 [−0.66; 0.57] | 0.87 [0.81; 0.95] |

The last row **is not a number from a paper**: it is the RMSE of the `calc` of FreeSolv v0.52's
`database.txt` against its own `expt`, computed by us over these same 38 molecules (over the whole
database, n = 642, it gives 1.542). Its CI is the only one **without** propagated σ (FreeSolv
publishes `calc_fs_u`, which we do not use): it comes from a plain bootstrap over molecules, with a
different seed. Our three rows do carry it.

**MBAR's σ was not thrown away, and it does not underestimate by an order of magnitude.** Comparing
median against median (which is the only legitimate thing: `sqrt(<σ²>)`, 0.107 / 0.120 / 0.108, is an
RMS and sits above the median when the population of σ is skewed), the **median** σ_MBAR is 0.095
(`resp`), 0.096 (`abcg2`) and 0.097 (`bcc`), against an implicit σ from halves
(median|m1−m2|/1.349) of 0.093, 0.117 and 0.116. In `resp` they agree; in `abcg2` and `bcc` the
implicit one is ~20 % **larger**, that is, there MBAR underestimates a little. And the control is
**one-sided**: both halves come from the same trajectory, they share equilibration and initial
configuration, so being correlated they return a σ smaller than the real one. **It is no substitute
for independent replicas**, of which there are none. What it does rule out is an order-of-magnitude
error. The floor is ~15 times smaller than the RMSE, and that is why propagating it **does not move
the CIs**: with σ and without σ the RMSE of `resp` comes out 1.67 [1.05; 2.33] and [1.05; 2.34].
**The uncertainty of these metrics is from sampling molecules, not from sampling MD.** The
**experimental** floor of the selection, `sqrt(<u_expt²>)`, is 0.496 — **4.6 times the MD one** — and
**is not propagated into any CI**: the intervals above treat the experimental value as exact. Two
reasons for not doing it and for declaring it anyway: in the **paired** comparisons the experimental
error cancels (they are the same molecules), and that is where the verdict lies; and that 0.496 is
mostly **filler**, not measurement — **23 of the 38** carry `expt_u` = 0.6 exactly, which is the
default value that FreeSolv assigns when the source gives no other. Where it would weigh is in the
comparison with the 642, whose mix of uncertainties is different.

**The three charge levels cannot be told apart** (**paired** bootstrap, the same resampled indices in
both sets so that the between-molecule variance cancels, each set with its own MBAR σ; a negative
sign = the first one has less error):

| paired | n | dRMSE | dMUE |
|---|---|---|---|
| `resp` − `bcc` | 38 | −0.53 [−1.13; +0.20] | −0.18 [−0.53; +0.15] |
| `abcg2` − `bcc` | 38 | −0.69 [−2.15; +0.68] | −0.34 [−1.08; +0.28] |
| `resp` − `abcg2` | 38 | +0.16 [−0.81; +1.13] | +0.16 [−0.42; +0.74] |

All six intervals cross zero. **No charge level is better than another in a detectable way with
n = 38**, and the apparent order of the RMSEs (abcg2 < resp < bcc) does not survive: **a single
molecule fixes it**. That is **measured, not assumed**: a complete leave-one-out over the 38 (taking
each one out and looking at whether the order changes, without choosing any) gives that the order
**flips in 1 of 38**, and that 1 is the sugar. Note that this is not a second piece of evidence
independent of the previous one, it is the same one: the probability that the sugar does not fall
into a resample is (37/38)^38 = 0.36, so that ~36 % of «sugarless» resamples is part of what widens
the paired CIs. Taking out the α/β-D-glucopyranoside (`mobley_9534740`, the one with the largest
|error|) the order flips — `resp` 1.29 [0.97; 1.60], `bcc` 1.37 [1.02; 1.73], `abcg2`
1.53 [0.92; 2.15], FreeSolv calc 1.56 [1.11; 1.99], n = 37 — and the paired comparisons still cross
zero (the
largest, `resp` − `abcg2`, −0.24 [−0.98; +0.49]).

**The worst ones.** The only large and shared outlier is that sugar: expt −25.47, and **everything
based on GAFF under-solvates it**, FreeSolv's published computed value included (+7.38); ours +6.64
(`resp`), +10.68 (`bcc`) and +0.30 (`abcg2`). It is the most negative experimental value of the
selection.

A scatter of **10.4 kcal/mol between charge sets on the same molecule**, with the same GAFF2 and
the same input geometry (`lig_ref.pdb` md5-identical), forces one to ask whether it converged. **The
diagnostics say that the scatter is real and that the one not to be believed is ABCG2's:**

| sugar | ΔG | σ_MBAR | halves | \|m1−m2\| | overlap_min |
|---|---|---|---|---|---|
| `resp` | −18.83 | 0.219 | −18.60 / −18.93 | 0.33 | 0.117 |
| `abcg2` | −25.17 | **0.383** | −26.54 / −25.58 | **0.96** | **0.025** |
| `bcc` | −14.79 | 0.213 | −14.33 / −15.03 | 0.70 | 0.069 |

All three |m1−m2| are **ten times smaller** than the scatter, so the scatter **is not a lack of
convergence**: it is produced by the charges. But the `abcg2` point is, on all three diagnostics at
once, **the worst of the 114 runs**: it has the largest σ of its set (max 0.383), the
largest |m1−m2| (max 0.96) and it is **the only molecule in the whole batch with
`overlap_min < 0.03`** (0.0254). That is to say that the +0.30 that leaves ABCG2 almost nailed to
the experimental value is **the least reliable number of the campaign**, and that **reinforces**
the verdict: the order of the
RMSEs is not only fixed by a single molecule, it is fixed by the worst point we measured. For
context, the other sets: `resp` max|m1−m2| 0.70 and 0 molecules with overlap_min < 0.03; `bcc`
max 0.74 and 0. Apart from it, the 10 worst of each set **barely overlap**: each charge level fails on
different molecules (the worst of `abcg2` is dimethyl sulfone, +6.07, where `resp` gives +0.17 and
`bcc` +0.77; **and that one did converge** — σ 0.082, |m1−m2| 0.10, overlap_min 0.085 — so it is a
real failure of ABCG2 on that sulfone, not sampling noise). We looked for a chemical pattern and **we
did not test for it properly**: with the functional groups of `groups.txt` only 5 groups reach n ≥ 3,
and the only partition with a reasonable n that we tested was by element — the 10 molecules with S
give |err| 0.86 / 1.37 / 1.23 (resp/abcg2/bcc) against 1.24 / 0.84 / 1.35 for the other 28, with the
signs of the effect not matching between sets, and those that have F are n = 3. But «it has S» **is
not a chemical hypothesis**: it lumps together thiols, a disulfide, a sulfoxide, a sulfone, esters of
S(VI) oxoacids, a sulfonyl chloride, a carbamate and a thiophosphate. That nothing comes out there
says nothing. The honest thing is: **with n = 38 and without a CI per group, this design cannot
detect a chemical pattern**, so we do not claim there is none. What can be seen are molecule-by-
molecule failures plus a polyhydroxylated sugar that is hard for GAFF. (A clue that is **not** enough
to claim anything: of the 5 worst of FreeSolv's published computed value over these 38, three are
esters of S/P oxoacids and all three are **over**-solvated — chlorpyrifos −4.58, methyl
methanesulfonate −3.95, dimethyl sulfate −3.31. n = 3.)

The only thing that almost comes off zero is the **bias** of `resp`: +0.48 [−0.01; 1.01], in the
direction of under-solvating. **The CI includes zero**, so it is not a demonstrated bias either, and
besides almost half of it goes away with the sugar (without it, +0.31 [−0.10; 0.71]). Apart from
that, `resp` resembles FreeSolv's computed value more (RMSE 1.60) than `abcg2` does (2.40), but that
**does not follow** from the bias: FreeSolv's computed value has an MSE of −0.06 over these 38, so a
bias of +0.48 **moves** `resp` away from it. The resemblance has to come from the
molecule-by-molecule correlation, which we did not measure separately. **No default is changed**:
with n = 38 there is no evidence for preferring one charge level over another in hydration.

This **does not refute** the improvement of ABCG2 over AM1-BCC. With the source above (He et al.
2025, Table 2, n = 642, GAFF2) that improvement is an MUE going from **1.22 to 0.57**, a difference
of −0.65, which falls **inside** our paired CI (dMUE −0.34 [−1.08; +0.28]). The table in §4 now cites
**these two numbers**: the pair «1.03 to 0.37» that it cited before **had no source in the repo** and
was replaced (scientific review of 19/11). Our measurement goes in the same direction and is not
enough to settle it; to tell it apart one would need a good deal more than 38 molecules.

**Two limits of the comparison, so as not to read too much into it.**
1. **The free energy protocol is not the same.** He et al. use AMBER22 + ACES (TI with HREMD),
   11 λ states, **4 independent runs** per system and 2.0 ns of HREMD per λ after 3.5 ns of
   equilibration, with an explicit vacuum leg. Ours is GROMACS + MBAR, 20 states, 500 ps per
   window, **a single run**, `couple-intramol = no`. That is, between the two numbers it is not
   only the subset of molecules that changes.
2. **The geometry on which the charges are derived is not common to the three sets.** `lig_ref.pdb`
   is md5-identical, so what is **simulated** is the same; but mdprep's RESP does not optimise the
   geometry by default (`h-only`, `resp_worker.py`), so it comes from the ETKDG+MMFF conformer,
   whereas `abcg2`/`bcc` go through antechamber → sqm, which **does** optimise to AM1, and He's
   published RESP optimises to HF/6-31G(d). It matters exactly where the analysis leans: the sugar
   is a flexible polyol, the textbook case of RESP's conformational dependence.

**Bibliographic context.** There is a published value for **the same three charge models**
on FreeSolv with TIP3P: He, Man, Yang, Lee & Wang, «ABCG2: A Milestone Charge Model for Accurate
Solvation Free Energy Calculation», *J. Chem. Theory Comput.* **2025**, 21, 3032-3043,
doi [10.1021/acs.jctc.5c00038](https://doi.org/10.1021/acs.jctc.5c00038), Table 2, n = 642 (the paper
**gives no uncertainty** for these RMSEs):

| | GAFF2/ABCG2 | GAFF2/RESP HF/6-31G* | GAFF2/AM1-BCC | GAFF/AM1-BCC |
|---|---|---|---|---|
| published, n = 642 | 0.99 | 1.48 | 1.71 | 1.54 |
| ours, n = 38 | 1.51 [0.91; 2.15] | 1.67 [1.05; 2.33] | 2.20 [1.10; 3.37] | 1.95 [1.20; 2.68] |

**The four published RMSEs fall inside our 95 % CIs, and in MUE 3 of 4** (the one that falls outside
is ABCG2: 0.57 published against 0.98 [0.65; 1.40]). But **«falling inside» here is not agreement, it
is barely compatibility**, and one has to say why: our bootstrap resamples the 38 as if they were a
random sample of the population of the 642, and **they are not** — the selection is by greedy
coverage of functional groups plus hard filters (LEEME). The proof that the populations differ
systematically is in the table itself: the **same** model and protocol gives 1.95 here against 1.542
over the 642. That factor of ~1.26 is a **selection effect, not noise**, so the comparison with the
literature has **little power** and the honest thing is to say that they **do not contradict each
other**, not that they agree. The order of the points matches the published one (ABCG2 < RESP <
AM1-BCC), which is a **weak** corroboration: we do not resolve it and it flips when one molecule is
taken out.

The published 1.54 for GAFF/AM1-BCC matches the one we get from `database.txt` (1.542 over
n = 642), but **that is not an independent verification**: footnote `e` of that same Table 2
says that that row was analysed «from the original raw calculation data in ref 19», which is Matos 2017,
that is, **the same source** `database.txt` comes from. What it confirms is that we read the right
column, nothing more. The historical baseline is also in Duarte Ramos Matos, Kyu, Loeffler, Chodera,
Shirts & Mobley, *J. Chem. Eng. Data* **2017**, 62, 1559-1569,
doi [10.1021/acs.jced.7b00104](https://doi.org/10.1021/acs.jced.7b00104) (GAFF 1.7 + AM1-BCC +
TIP3P, 20 λ × 5 ns, MBAR: RMSE 6.4 ± 0.3 kJ/mol = **1.53 ± 0.07 kcal/mol**, MUE 4.7 ± 0.2 kJ/mol, the
paper reports in kJ/mol) and in Mobley & Guthrie, *J. Comput. Aided Mol. Des.* **2014**, 28, 711-720,
doi [10.1007/s10822-014-9747-x](https://doi.org/10.1007/s10822-014-9747-x) (RMSE 1.51 ± 0.07,
MUE 1.14 ± 0.04, but with heterogeneous accumulated protocols, as the 2017 paper itself makes clear).

**Scope, stated as such.** n = 38 neutral molecules, 3-25 heavy atoms, without iodine and with
experimental uncertainty ≤ 0.6; **a single run per molecule-set** (there are no replicas: the
uncertainty of each ΔG is MBAR's plus the halves control, not an SD between runs); 500
ps/window against FreeSolv's 5000; and the `.mdp` differences declared in the LEEME (order-4 PME,
Verlet scheme, C-rescale). This measures **charges on small molecules in water**, not
protein-ligand affinities.

Outputs: `RESUMEN.txt` and `tabla_dG.tsv` in the lab server's `freesolv/` folder (rc=0 with
`--exigir resp,abcg2,bcc`). The summary was regenerated with the extended `analisis.py` and gives an
**identical** result when run on the PC over the same 114 `dG.json`. Figure:
`tools/presentation/Fig_p5_freesolv.png`, which is regenerated with `fig_p5_freesolv.py` by passing it
the P5 folder. The defect in `analisis.py` itself that turned up while harvesting is in **F199**.

### 12.21 `dock --dock-engine vina-gpu` end to end — the lab server, 2026-11-19

**What was run.** The complete `mdprep dock` (not the bare binary) on 1OWE, with the same work dir
for both engines: receptor and ligand prepared by mdprep, 20 Å box centred on the centroid of the
reference ligand `675`, `publication` preset (3 independent runs with convergence measurement).
Hardware: RTX 2080 SUPER. Scripts and logs on the lab server, `~/pruebas_vinagpu_20261119/`.

> **With which binary (F222).** The whole `vina-gpu` column, including the score spread and the
> determinism further down, was measured with a local copy of the source **patched in a single place**:
> `main/main.cpp:142`, `setprecision(1)` → `setprecision(3)` in `vina_remark()`. With the binary just
> as upstream compiles it the affinities come out with **one** decimal (F193), so `score_spread`
> can only be 0.0 or 0.1 and these numbers can neither be reproduced nor measured. The patch is not
> distributed and is not recommended (§5.29). The `vina-cpu` column does not need it: Vina 1.2.7
> already gives three decimals.

| | `vina-cpu` (default) | `vina-gpu` |
|---|---|---|
| best affinity | **−8.618** kcal/mol | **−8.628** kcal/mol |
| per run (n = 3) | −8.606 / −8.618 / −8.615 | −8.628 / −8.613 / −8.606 |
| score spread | 0.012 kcal/mol | 0.022 kcal/mol |
| max. RMSD between top-1 poses | 0.055 Å | 0.264 Å |
| convergence verdict | **CONVERGE** | **CONVERGE** |
| poses within `energy_range` 4.0 | 19 | 11 |
| wall time of the stage (3 runs) | 20.3 s | 4.7 s |

**Agreement between engines:** ΔE = **+0.010 kcal/mol** and RMSD of the top-1 pose = **0.275 Å**
(22 heavy atoms), consistent with what was measured before by hand on the bare binary (ΔE 0.006-0.044
kcal/mol, RMSD 0.27-0.32 Å).

**Determinism through mdprep (what the fixed-seeds invariant demands):** 3 independent work dirs,
`--dock-runs 1 --seed 42` → **identical md5** of the `dock_out.pdbqt` (`825214847380b2…`), affinity
−8.628 kcal/mol with a spread of **0.000** (n = 3) and RMSD 0.000 Å against the first. A previous
batch of 6 runs, also through mdprep, gave the same three zeros (n = 6).

**What this run does NOT say.** It is **one** system, n = 3 runs per engine: it is not docking
validation. That was done separately and is in **§12.22** (Astex with a 25 Å box redone with GPU):
it gives no reason to change the default either. The publishable presets are still measured only with
Vina CPU.

**What came out of here:** F195 (the centre truncated to 4 decimals; the table above is already with
the fix) and F194 (`CL_OUT_OF_HOST_MEMORY`, declared limit of the external engine since 23/12;
§5.29).

**Hard limitation of the engine (F233):** a ligand with a ring that Meeko **opens** in order to
sample it —any **non-aromatic ring of ≥ 7 atoms**, its `min_ring_size`; a macrocycle is not needed,
a benzodiazepine already qualifies— **cannot be docked with Vina-GPU 2.1**: Meeko marks the ends
with glue atoms (`G0`/`CG0`) that Vina CPU 1.2 understands and the GPU engine's type table does not
have. mdprep aborts before invoking the binary. It cannot be fixed without patching the engine, and
it is one more reason for the default to remain `vina-cpu`. In the Astex redocking with GPU it hit 2
of 82 (1MZC and 1U4D), which are reported as **not run with this engine** instead of being rescued
with a different ligand preparation.

**Not verified:** multi-cavity (`--pockets 2`) with the GPU engine, the `--gpu-box-limit` path with
a real `-DLARGE_BOX` binary, `crossdock`/`pool` with GPU, and QuickVina-W-GPU 2.1 (compiled, never
run).

### 12.21 bis The same `dock --dock-engine vina-gpu` on another GPU, and F194 reproduced — the GPU station, 2026-11-23

**Why.** Up to here the GPU engine was compiled and measured on a single machine (the lab server, RTX 2080
SUPER), and the F194 retry (added on 22/11) had never run against a real GPU: it was
verified only with a fake binary.

**Compilation.** AutoDock-Vina-GPU 2.1, upstream DeltaGroupNJUPT commit `180272b8`, the same recipe as
the lab server: boost 1.77.0 (same sha256 of the tarball), `make source` to regenerate this card's kernels,
`-DOPENCL_3_0 -DNVIDIA_PLATFORM -DSMALL_BOX`. Difference from the lab server: OpenCL headers and loader from the
system (`opencl-c-headers` 3.0, ocl-icd) instead of those of the conda env and the CUDA 11.2 loader.
**Both** binaries were left compiled: the one **patched** to 3 decimals from F193 (md5 `ab71f27e…`, the
one used for everything below, the same as on the lab server) and the **unpatched upstream** one alongside (md5
`264ca351…`, which prints `-8.6` where the other prints `-8.628`). Scripts and logs in
`~/scratch_vinagpu/`.

**OpenCL on Blackwell:** the RTX 5080 is seen without any trouble — a probe of our own gives platform
«NVIDIA CUDA, OpenCL 3.0 CUDA 13.2.82», `CL_DEVICE_VERSION` «OpenCL 3.0 CUDA», `CL_DRIVER_VERSION`
595.71.05, 84 CU, 15.5 GB, and it compiles kernels with `-cl-std` 1.2/2.0/3.0. The
`Kernel*_Opt.bin` come out `sm_120` (the lab server: `sm_70`/`sm_75`), which is exactly why they have to be
regenerated on each machine. A stumble of the env itself, not of the card: F290.

**The result is identical to the lab server's.** Same system (1OWE, receptor and ligand copied from the lab server, same
md5), same box and same centre, `publication` preset:

| | the lab server (RTX 2080 SUPER, driver 550.163.01) | the GPU station (RTX 5080, driver 595.71.05) |
|---|---|---|
| best affinity | −8.628 kcal/mol | **−8.628** kcal/mol |
| per run (n = 3) | −8.628 / −8.613 / −8.606 | **−8.628 / −8.613 / −8.606** |
| score spread | 0.022 | **0.022** |
| max. RMSD between top-1 poses | 0.264 Å | **0.264 Å** |
| verdict | CONVERGE | **CONVERGE** |
| poses within `energy_range` 4.0 | 11 | **11** |
| md5 of the `dock_out.pdbqt` (`--seed 42`) | `825214847380b2ab83d0483cd9a8a69a` | **`825214847380b2ab83d0483cd9a8a69a`** |
| wall time of the stage (3 runs) | 4.7 s | 5.1 s |

The md5 row is not the same measurement in the two columns: the lab server's comes from n = 12 runs on that
machine, the GPU station's from 3 determinism checks (3 work dirs, `--dock-runs 1 --seed 42`).

The two binaries (compiled separately) gave the same output with this input; the full md5
only with seed 42, and the per-run affinities of the preset match for all three seeds. Unlike
what was observed in F237 (DFR1, Vina CPU, 2 machines), with 1OWE the GPU engine gave identical
output on the 2 GPUs tested. They are different systems and different engines: it is not known
whether the difference is the engine's or the system's.

**F194 on a real GPU.** Reproducing the conditions of 19/11 (back-to-back invocations, different ssh
sessions): **0 failures in 63 invocations**. Launching three sessions **at once**: **3 failures in 21**.
The controlled experiment (k simultaneous processes, 10 rounds per k) identifies a **sufficient
trigger** —it does not settle the cause, which is still not instrumented—: k = 1 → 0/10;
k = 2 → 10/20; k = 3 → 20/30; k = 4 → 30/40: **60 failures in 90 processes, with exactly 1
survivor in each of the 30 rounds with k = 2-4**. A single process takes up ≈ 11.4 GB of the card's
16, the same with `--thread` 2000 and 8000.
Detail, what was ruled out and what remains unverified: **F194** in ANALISIS.md.

**The retry worked in 2 of the 2 stages that retried.** The two that collided recovered on their own
(one with 2 attempts, the other with 3) and produced a `dock_out.pdbqt` **md5-identical** to that of
a clean run with the same seed, which
is what the retry promises: the same run, not another sample. Each attempt came out as a WARNING
naming F194. What it does **not** solve: the fixed pause synchronises those that collided and they
can collide again (**F292**), so the rule of use is one GPU docking at a time on each GPU.

**A defect of the record, found here:** counting the retries forced us to read the record, and the
per-run list was in no file (the requested n overwrote it). Fixed in **F291**; the figures for
`runs_attempts` above are already with the fix.

**Not verified in this test:** QuickVina-W-GPU 2.1 (it was not compiled here), `--gpu-box-limit` with
a `-DLARGE_BOX` binary, multi-cavity, `crossdock`/`pool`, and any system other than 1OWE.

### 12.22 Astex redocking with the GPU engine, against the CPU one — the lab server, 2026-11-20

**What was measured and why.** All the project's docking validation is done with Vina CPU
(§14.3). Redoing it with `--dock-engine vina-gpu` is the only thing that would even allow the
default to be discussed. The same experiment, one single thing different: the engine
(`tools/validation/redock_posebusters/run_pb25_gpu.sh`, the same `plan_pb25.csv`, the same
`refs/<PDB>.pdb`, the same 25 Å box at the same centre, the same SMILES at pH 7.4).

**Declared difference of the experiment:** the `exhaustiveness 32` of the `publication` preset **does
not exist** in Vina-GPU (§5.29); the effort is set by `--gpu-thread` and `--gpu-search-depth`, which
were left at **mdprep's default** on purpose, because that is what anyone who types
`--dock-engine vina-gpu` gets. Those defaults **are the published parameters** (verified 2026-11-20
against Table I of Tang et al.: `thread 8000`, `search depth heuristic`, and the binary's heuristic is
their Eq. 8, because `rilc_bfgs` is 1 by default). That is, what is compared is «GPU just as its
authors published it» against «CPU with the publishable preset», which is **4× Vina's default
exhaustiveness**: the asymmetry of effort is on the CPU side and is part of what the table below does
not separate.

**Why the summaries are not compared head on.** CPU left 76 analysable systems and GPU 80, and **they
are not the same set**: the CPU run is from 11-12/11 and the GPU one uses today's code, with
later fixes (7 systems work only on GPU, 3 only on CPU). That difference **is not the engine's**. The
**common** set is compared, and since it is the same ligand docked by two engines, in a **paired**
way (`tools/validation/redock_posebusters/compare_cpu_gpu.py`).

**Result (n = 71 in common, without 1GPK and 1OF6 because of F144), top-1 pose:**

| engine | hits (RMSD ≤ 2 Å) | Wilson CI95 |
|-------|----------------------|-------------|
| Vina CPU (exhaustiveness 32) | 43/71 = **60.6 %** | [48.9; 71.1] % |
| Vina-GPU 2.1 (defaults) | 38/71 = **53.5 %** | [42.0; 64.6] % |

**What really decides is the paired comparison:** 66 concordant and **5 discordant, all 5 in favour
of CPU and none in favour of GPU** (1IG3, 1L2S, 1R55, 1Y6B, 1YGC). Exact McNemar **p = 0.062**. On the
best of the 20 poses (search, not ranking) the difference shrinks: CPU 57/71 = 80.3 %, GPU 54/71 =
76.1 %, 4 against 1 discordant, p = 0.375.

**Conclusion: the default is NOT changed.** With α = 0.05 the difference does not reach significance,
so **it is not demonstrated that GPU is worse**; but neither is there anything to support it being
equivalent, and **the sign is unanimous** (5-0 in top-1, 4-1 in the best pose). The two engines agree
on the vast majority of the systems —median of |RMSD(CPU) − RMSD(GPU)| = **0.04 Å**— and disagree
strongly on a few (1IG3 8.78 Å, 1L2S 6.26 Å, 1T9B 6.15 Å). `vina-cpu` remains the default.

**What this run does NOT say.** It does not separate «the engine» from «the engine's defaults»: a
batch with a high `--gpu-search-depth` could close the gap and it was not measured. Nor was the CPU
run repeated with today's code, which is what would make the whole 84 systems comparable.

**What came out of here:** **F233** (rings that Meeko opens: 1MZC and 1U4D, not run with this engine)
and **F231** (the binary that does not load its libraries). **F194** (`CL_OUT_OF_HOST_MEMORY`) **did
not recur** in this campaign: 0 appearances in the logs of the 84.

**Evidence:** `~/redock_pb25_gpu/` (`progreso.txt`, `logs/`, `RESUMEN.txt`,
`RESUMEN_F144.txt`) and a copy in `$MDPREP_VALIDATION_BASE/validacion_20261111/redock_posebusters/gpu_20261120/`
(it includes `comparacion_pareada.txt` and the `pb_top1.csv`/`pb_best.csv`).

### 12.22 bis The three questions that §12.22 left open — the lab server, 2026-11-20

§12.22 compared CPU from 11-12/11 against GPU from 20/11 over the common set
(n = 71) and said that it could not separate three things. The chain
`tools/validation/redock_posebusters/job_chain_20261120.sh` (three batches of the
84 systems, finished with rc = 0) separates them. Output in
`$MDPREP_VALIDATION_BASE/validacion_20261111/redock_posebusters/cadena_20261120/`.

**1. The old code was NOT a confounder.** CPU from 11/11 against CPU from 20/11, the same
flags and the same 6 cores, the only thing different being the mdprep version: **73 concordant and
0 discordant**, median |ΔRMSD| = **0.00 Å**. They are the same run. What did change
is the **coverage**: today 82 systems are analysable against 76 (1OF1, 1UNL,
1UOU, 1W1P, 1W2G, 2BM2 and 2BSM come in). That is, today's code rescues systems that used
to fail and does not touch the pose of those that already worked.

**2. The clean pair confirms what §12.22 said, with more n.** Same code, n = 78: CPU
**60.3 %** [49.2; 70.4] against GPU with the published parameters **53.8 %** [42.9;
64.5]; 73 concordant, **5 discordant and all 5 in favour of CPU**, exact McNemar
**p = 0.062**. It reproduces exactly the 5-0 and the p = 0.062 that had been measured over
n = 71.

**3. The gap was EFFORT, not the engine.** Raising `--gpu-search-depth` above the
heuristic one, the GPU engine recovers **the same five systems** it was losing (1IG3, 1L2S,
1R55, 1Y6B, 1YGC):

| variant | n | top-1 (RMSD ≤ 2 Å and PB-valid) | best-of-20 |
|---|---|---|---|
| CPU, `publication` preset (exhaustiveness 32) | 78 | 60.3 % [49.2; 70.4] | 80.8 % [70.7; 88.0] |
| GPU, published parameters (heuristic) | 78 | 53.8 % [42.9; 64.5] | 76.9 % [66.4; 84.9] |
| GPU, `--gpu-search-depth 25` | 78 | **60.3 %** [49.2; 70.4] | 80.8 % [70.7; 88.0] |
| GPU, `--gpu-search-depth 50` | 78 | 59.0 % [47.9; 69.2] | **82.1 %** [72.1; 89.0] |

Against CPU with the same code, GPU with `sd = 50` gives **77 concordant and 1 discordant**
(top-1, p = 1.000) and in best-of-poses 82.1 % against 80.8 % (p = 1.000): **indistinguishable
at this n**. `sd = 25` and `sd = 50` differ from each other in a single system, that is, the
difference between them is noise.

**PB-valid was 100 % in the five variants** (78/78, 80/80, 74/74): what separates the
variants is the RMSD, never the chemical validity of the pose.

**The default remains `vina-cpu`, and now it is known why.** Not because the GPU engine
is worse —with enough effort it ties— but because **with the parameters that the paper
publishes it is worse (5-0)**, and `sd = 25`/`sd = 50` are **an experiment of ours**: Tang *et
al.* publish the heuristic `search_depth` and no sweep for 2.1 (§5.29). Changing the
default to GPU would mean running with a parameter that has no published backing. It is
documented for anyone who wants the speed of the GPU engine and accepts that condition.

**F194 did not recur:** 0 of 164 logs in each GPU batch, 328 further invocations of the binary
without a single `CL_OUT_OF_HOST_MEMORY`. Cumulative since it was opened: 0 in 580 logs.

### 12.23 RESP campaign n = 48: our charges against Cagliari's published ones — the GPU station, 2026-11-21/22

What §14.3 was asking for with n > 1: how far **mdprep's whole protocol** departs from a
**published** Merz-Kollman RESP HF/6-31G(d), at the same level of theory and with the same ESP grid.
Until now the only measurement was NADPH against Ryde, n = 1 (§5.19).

**What ran.** `tools/validation/resp_vs_published/resp_campaign.sh` on the GPU station (16
cores, the ceiling in §14 is 20): the complete pipeline from the **SMILES** for the antimicrobials
imported from Malloci *et al.* 2015, with `--resp-geometry none` (the default) and
**`--refresh-params` compulsory**, because without it `param` would reuse the published entry —which
brings their charges— and the comparison would be circular. It finished with `rc=0`, 50/50
compounds, 2 h 31 min (log: `resultados_20261122/campana.log`).

**How it is compared** (`campana_antimicrobianos.py`, reuses `cmp_publicados.py`): by **united
atom** (each heavy atom plus the charge of its H), with the published → ours mapping resolved by
**isomorphism of the heavy-atom graph** with RDKit, because the order of the atoms does not match.
Among the isomorphisms, the ones that do not conserve the number of H per heavy atom are discarded
first, and only among those that remain is the one with the lowest RMS taken.

**Result, n = 48 compounds (1286 united atoms):**

| | median | range |
|---|---|---|
| RMS per compound | **0.101 e** | 0.034 (clavulanic acid) – 0.251 (nocardicin) |
| max \|Δq\| per compound | 0.287 e | 0.077 – 0.869 e |

The choice of isomorphism **moves nothing**: in 0 of 48 compounds does the worst isomorphism depart
from the chosen one by more than 0.01 e, so what is measured are the charges and not the symmetry.

**What this number says and what it does NOT say.** The two sets are at the same level, but they
differ in **four things at once**: the program (their Gaussian09 against our Psi4), the geometry
(their B3LYP/6-31G(d,p)+PCM against RDKit/MMFF), the **conformer** —which is the dominant error of
the ESP of a single conformation, §5.19— and the RESP fitting scheme. So it is an **upper bound on
the total spread between two independent implementations**, not a measure of how much Psi4 and
Gaussian09 differ. To isolate the program, **variant A** is still missing (our RESP on the geometry
they publish), which cannot be launched today: the CLI has no way of injecting an `.sdf` as the
input geometry.

Against the previous reference: the **n = 1 of NADPH vs Ryde (0.163 e)** falls inside this
distribution, in its upper part. It is not that we now agree better: it is another molecule and
another geometry situation (there, that of the 5G6R crystal).

**What the campaign uncovered: F238.** Two compounds gave a different number of H per heavy atom. It
was not our RESP: the published `.sdf` of `panipenem` and `tigecycline` carries an **incomplete
valence** and its `.prep` has those same atoms, that is, what is published parameterises a species
that is not the molecule of the name. See ANALISIS.md F238; the two entries were withdrawn from the
library (**48** remain).

### 12.24 Level A: our heme-site charges against Shahrokh 2012, with the geometry FIXED — the GPU station, 2026-11-27

What §13.1 needed to decide: whether the RESP that mdprep derives for a heme **with a ligand on the
Fe** resembles the only published set (Shahrokh, Orendt, Yost, Cheatham III,
*J. Comput. Chem.* **33** (2012) 119-133, doi:10.1002/jcc.21922) closely enough to use ours, or
whether theirs has to be brought in. That material is not free and is **not in the repository**:
It was supplied for the project and used outside the repository.

**The design.** The only thing that isolates the method is to run **our** ESP + RESP on **their
geometry**. The published F-HM model (heme + blocked cysteinate) was built and
`mdprep mcpb --mcpb-steps qm,3 --mcpb-no-opt --mcpb-fc empirical --mcpb-water-angle gaff2` was run,
so that `needs_hessian()` is False: a single SCF + ESP per state, with no optimisation and no
gradients. Large models of 95 / 97 / 96 atoms (IC6, DIOXY, CPDI), charges −2 / −3 / −2 and
multiplicities 6 / 1 / 4, all from the source. The ACE/NME caps, which the supplementary material
does not bring, are manufactured by MCPB from a flanking GLY built with tleap and placed by Kabsch
onto N/CA/C/CB of the published Cys (RMSD 0.067-0.072 Å): it is the declared assumption of the
experiment.

**The control.** Pairing by atom name, verified against coordinates: 83/85/84 atoms on each side, no
name without a partner and a **maximum coordinate deviation of 0.0000 Å**. The charges are read from
`HM1/FE1/CM1/OY1.mol2` (header `RESP Charge`), not from antechamber's `HEM.mol2` (header `bcc`),
which is the trap of F399. The sum over the site gives the exact integer in all three.

**Result, by united atom over the macrocycle (n = 42 per state):**

| state | RMS | mean | our Fe | Shahrokh's Fe | Δ(Fe + 4 N) |
|---|---|---|---|---|---|
| IC6 | 0.2175 e | −0.013 | +1.028 | +0.249 | −0.788 |
| DIOXY | 0.2546 e | −0.014 | +1.079 | +0.029 | −0.804 |
| CPDI | 0.1038 e | +0.000 | +0.785 | +0.262 | +0.471 |

**Where the disagreement is (what gives the reading):** |Δq| against the distance to the Fe.

| state | 4 N (n=4) | 2.0-3.5 Å | 3.5-5.0 Å | > 5.0 Å (n=18) |
|---|---|---|---|---|
| IC6 | 0.412 | 0.270 | 0.207 | **0.081** |
| DIOXY | 0.554 | 0.312 | 0.182 | **0.059** |
| CPDI | 0.020 | 0.098 | 0.165 | **0.081** |

At the periphery the two protocols agree to within 0.059-0.081 e, below the 0.10 e threshold and
comparable to the project's implementation floor (0.042 e, §5.25 V3) and to the internal spread of
Henriques' RESP variants (0.018-0.095 e, F399). **The whole disagreement lives in the Fe
coordination shell.**

**Verdict.** None of the three states passes the criterion agreed for the project (RMS ≤ 0.10 e and
|Δ(group sum)| ≤ 0.10 e): DIOXY exceeds 0.25 e and all three fail the group sums by a factor of 5 to
8. For a heme with a ligand on the Fe, the region where they differ is precisely the one that
governs the chemistry, so **the decision taken for the five-coordinate case is extended to DIOXY and
CPDI: use Shahrokh's parameters via `--metal-site-params`.**

**What this number does NOT say.** It does not say that our charges are worse. The experiment
isolates the geometry but does **not** decompose the two known confounders, which act in the same
place and with the same measured magnitude: the Fe/N partition that the ESP does not determine
(F400) and their ECP basis set (LACVP against our all-electron 6-31G*; F402 measured 0.73 e of
basis-set effect on an Fe charge). Our Δ(Fe) are +0.52 to +1.05 e, of the same order. **n = 1 model
per state.** Detail in ANALISIS.md **F460**.

---
**Extension (2026-11-28): with the Fe imposed, and what remains measured.** Only the two-stage RESP
fit was redone on the already computed ESP, pinning the Fe to each state's published value (**with
no new QM**). The controls reproduce the original fit to 4-6 × 10⁻⁶ e.

| state | free RMS (n=42) | RMS with the Fe imposed | periphery | cost of the fit |
|---|---|---|---|---|
| IC6 | 0.2175 e | 0.1187 e (−45 %) | 0.0835 | **+31.9 %/e** |
| DIOXY | 0.2546 e | 0.1820 e (−28 %) | 0.0610 | +2.9 %/e |
| CPDI | 0.1038 e | 0.1180 e (**+14 %**) | 0.0807 | +1.7 %/e |

None drops to the periphery band: **the difference with Shahrokh is not the Fe/N split**, or at
least not in general. In DIOXY imposing the Fe is cheap and the disagreement survives (it stays in
the 4 N and in the SG, the S-Fe-O₂ axis); in CPDI it **gets worse**, because the free fit already
agreed with the published one on the four N to within 0.020 e. And in IC6, the only
**five-coordinate** one, imposing it costs **+31.9 %/e**: above the worst Fe-S cluster (F401) and 35
times heme c (F400), that is, there the ESP **does** determine the charge of the Fe. That bounds the
scope of the F401 recommendation ("heme: impose it, it costs ~1 %"), which holds for a
six-coordinate heme and not for a five-coordinate one: **decision open**.

The practical conclusion of this section **does not change**: not even with the Fe imposed is the
agreed criterion met, so for all three states Shahrokh's parameters are used via
`--metal-site-params`.

---

### 12.25 Real end-to-end multi-ligand: `--extra-ligand`, `--analyze-ligand`, `--exclude-ligand` — the lab server, 2026-11-28

Up to here the multi-ligand path (§5.35) and the flags of F420-F423 were covered **only by unit
tests**: none of those routes had ever run against real AmberTools. This closes it.

**The system: 7B7G, the BAZ2A bromodomain with TWO co-bound fragments.** PDB entry
«BAZ2A BROMODOMAIN IN COMPLEX WITH COMPOUNDS MS04 AND B11», 1.43 Å, chain A, 105 residues
(1794-1898, **with no gaps**: `REMARK 465` empty). The two ligands are at **occupancy 1.00 and with
no altloc**, and the asymmetric unit has **nothing else** than protein, the two ligands and waters:
no metals, no ions, no cryoprotectants, so there is no `--keep-ions` / `--keep-waters` decision
mixed in with what is to be tested.

| | mdprep resname | CCD | formula | formal charge | heavy atoms |
|---|---|---|---|---|---|
| MS04 | `MS4` | T1B | C12H13N5 | 0 | 17 |
| B11 | `B11` | T1E | C16H26N4O2 → C16H27N4O2⁺ | **+1** | 22 |

B11's +1 charge is its guanidine protonated at pH 7.4. The decision has **two** parts and both carry
a source (Perrin, *Dissociation Constants of Organic Bases in Aqueous Solution*, Butterworths
1965): **(a)** the guanidinium is protonated —the parent guanidine has a conjugate-acid pKa of 13.6
and alkylation does not lower it below the ≈ 12.5 of arginine's guanidinium, so at pH 7.4 it is
protonated with five units of margin—; **(b)** the piperidine amine is **not**, because it is
**anilinic** (the N is bonded to the aryl group): the conjugate acid of 1-phenylpiperidine has
pKa ≈ 5.5 and the two methoxy groups are **meta** (σm > 0), which lowers it still further. Without
(b) the molecule would be +2. The two SMILES were verified against the CCD formula with RDKit before
starting (C12H13N5 and C16H27N4O2⁺); the heavy skeleton is the same as the CCD's and the InChIKey
changes only in the protonation suffix (`NEBYSUCGTBALOK-UHFFFAOYSA-O` against `-N`).

> **Careful: `validate` CANNOT catch a wrong protonation.** It compares **heavy atoms**
> (`smiles_heavy`, `s10_validate.py`), and C16H26N4O2 and C16H27N4O2⁺ have the same heavy
> composition: the oracle's OK does not validate the +1. What validates it is the argument above.

> **The least well-founded parameter in the system sits right on that group.** In `B11.frcmod`, the
> three guanidinium torsions (`nu-cz-nu-c3`, `nu-cz-nu-hn`, `nu-cz-nu-c6`) come out by analogy
> with `X-c2-nh-X` and **`penalty score=462.5`**, the highest in the whole file (MS4 has none)
> and **4.6 times** the threshold that the project itself calls a weak analogy
> (`modres_param.HIGH_PENALTY = 100.0`). That warning exists **only** for modified residues: the
> ligand path from SMILES does not look at it and **nobody was warned** (`grep -c penalty` over the
> logs of the run: 0). What the RESP does resolve well is the **charge** (types `cz` + three `nu`,
> the two N-methyls equivalenced at −0.4697); what is not measured is the C–N **rotation barrier**,
> which with the substitute ends up well below that of arginine's guanidinium in ff14SB. For this
> plumbing validation it changes nothing; for a binding result on a guanidine, it would have to be
> looked at.

**Why this pair satisfies «the same site» —measured, not assumed.** Minimum distance between heavy
atoms of the two ligands in the crystal: **3.43 Å**. Protein residues at ≤ 4.5 Å: MS4 touches
**11** (Trp1816, Pro1817, Phe1818 —the WPF shelf—, Val1822, Leu1826, Val1827, Tyr1830, Cys1869,
Phe1872, **Asn1873** —the conserved asparagine— and Val1879: the textbook acetyl-lysine pocket),
B11 touches **3** (Asp1813, Trp1816, Leu1826), and they **share 2** (Trp1816 and Leu1826). That is:
MS4 occupies the pocket and B11 stacks on top, in the mouth of the same pocket. It is exactly the
situation in which the **set** defines a site that neither of the two molecules defines on its own,
which is what `mask_ligand_set` has to get right.

**How it was chosen, and what was discarded.** A search of the RCSB API (one protein, ≤ 260
residues, ≥ 2 non-polymeric entities, ≤ 2.2 Å, X-ray diffraction): 17,125 entries, filtered down to
264 by composition (≥ 2 ligands of 90-400 Da, elements ⊆ C,H,N,O,S,F,Cl,Br,I —no phosphorus— and
**no** metal-bearing entity), and for those the minimum distance between ligands was measured in the
downloaded structure. Discarded, with the reason:

- **5X72** (PDEδ + P59/P69), **3KFF**/**3KFG** (major urinary protein), **2GSP**, **32HC**,
  **3IP0**: minimum distance between the two ligands **< 0.5 Å**. They are not two co-bound
  molecules: they are alternative occupancies of the same site, which cannot coexist.
- **T4 L99A lysozyme series** (182L-188L, 3DN0-3DNA…): the second «ligand» is HED
  (dimerised β-mercaptoethanol) and it is **~10 Å** from the cavity ligand. They are two sites, not
  one.
- **mPGES-1 / hPGDS / GST** (5T36, 5T37, 5BQG, 4YL0, 6N4E, 9SN7): GSH + inhibitor in genuinely
  adjacent sites, but they are membrane trimers or obligate dimers and the site is at the interface
  between subunits: it multiplies the size of the system and brings in the membrane question.
- **1RAO** (HPPK + AMP + 6-hydroxymethylpterin diphosphate): a **genuine** and small two-substrate
  ternary complex (158 residues), but the two ligands are phosphorylated polyanions (≈ −5 between
  the two): it would mean debugging GAFF2 on a diphosphate and a RESP on a trianion while testing
  something else.
- **7G0R** (FABP4 + 4-methoxy-benzoxazol-3-amine + benzamide, 1.03 Å, 135 residues): excellent
  geometry, but the title names **a single** compound and the entry also brings SO4 and DMS, so
  the benzamide reads as a soaking additive and not as a second ligand of the study.
- **6RA1** (cyclophilin D + two norbornane fragments, 3.30 Å, sharing **4** residues of the active
  site) came **second and is just as defensible**. It lost for three things: 164 residues against
  105, 2.0 Å against 1.43 Å, and one of its fragments has an **8-membered lactam** that Meeko opens
  in order to sample it, which would put an unmeasured corner of the docking inside the
  multi-ligand test.


**The commands.** All with the same common block (the lab server, env `mdprep`, our own copy of the code in
`$MDPREP_VALIDATION_BASE/f450/src` via `git -c core.autocrlf=false archive`; the MD in `$MDPREP_VALIDATION_BASE`, never in `/`):

```
COMMON=(-o $RUN --system-name baz2a_2lig --structure 7B7G.pdb --chains A --no-cofactor
        --smiles 'CCc1ccc2c(c1)nc([nH]2)c3cnnn3C' --resname MS4 --charge 0
        --extra-ligand 'CNC(=[NH+]C)NC1CCN(CC1)c1cc(OC)cc(OC)c1:B11'
        --center-on xyz --center-xyz 10.91,1.75,-8.20 --box 26,26,26 --resp-cores 6)

python -m mdprep separate   "${COMMON[@]}"      # ... and the same for
python -m mdprep protonate  "${COMMON[@]}"      # protonate, ligprep, recprep, dock,
python -m mdprep ligprep    "${COMMON[@]}"      # param, placepose, assemble, tleap, validate
...
python -m mdprep md-inputs  "${COMMON[@]}" --prod-ns 2 --replicas 1
```

The centre of the box is the **measured centroid** of the 39 heavy atoms of T1B+T1E in the deposited
coordinates of 7B7G. The box is 26 Å and not the default 20 Å because the set measures
9.4 × 14.2 × 7.7 Å: with 20 Å there were 2.9 Å of margin in Y, with 26 Å there are ≥ 5.9 Å on all
three axes.

**Stages 1-11 ran all the way through, `rc=0`.** What each one did with the set:

- `ligprep` built the two SMILES (ETKDGv3 seed 42) → `lig.pdbqt` + `lig_B11.pdbqt`.
- `dock` docked **both at once** in the same box and split the output by `TORSDOF`:
  `dock_out_pocket1_runN.pdbqt` (MS4) + `dock_out_pocket1_runN_B11.pdbqt` (B11), with
  `extra_ligands: ["B11"]` and `affinity_is_of_the_set: true` in `dock_energies.json`.
- `param` parameterised **each one with its own formal charge**, taken from its SMILES and without
  anyone passing it on the console for the extra one: `MS4 charge(-nc)=+0` and `extra ligand B11
  charge(-nc)=+1`. Our own RESP HF/6-31G\* for both (Psi4, 6 cores: MS4 62 s of SCF over
  20,160 grid points; B11 started with 49 atoms).
- `placepose` put both into **the same pose #1** (`MS4_pose.pdb` 30 atoms, `B11_pose.pdb` 49
  atoms, reference Kabsch RMSD 0.808 Å).
- `assemble` wrote B11 as **a residue of its own, chain N, resseq 851**, 49 atoms.
- `tleap` loaded both `.lib`/`.frcmod` and `validate` gave **OK**.

**Check 2 — the output of `validate`:**

```
validate: box oct a=70.38 A -> minimum separation between the solute and its periodic image = 28.93 A (cutoff 9.0 A)
validate: net charge = -0.0000
validate: NATOM prmtop=23387 inpcrd=23387
validate: MS4=1 (expected 1) | no cofactor (apo mode)
validate: WAT=7195 Na+=26 Cl-=20 | salt=154.27 mM (asked for 150.0)
validate: extra ligand B11=1
validate: OK - consistent system (charge 0, NATOM matches, counts right).
```

**The docking of the set does NOT converge, and it has to be said.** Preset `publication` (exh=32,
3 independent runs, seeds 42/7961/15880): best affinities **−11.244 / −11.134 / −11.247
kcal/mol** (spread 0.113 kcal/mol, mean −11.208), but **only 2 of 3** runs find the same pose and
the maximum RMSD between top poses is **6.63 Å** looking only at the main ligand; with F451+F452,
which measure it **per ligand**, the worst is **12.98 Å** and it is B11. The automatic verdict is `DOES NOT CONVERGE`. It is not a defect of the
software: two molecules in the same box multiply the search space, and the preset calibrated for
one ligand is not enough. **For a publishable result with `--extra-ligand` the search effort has to
be raised**; here it was deliberately carried on, because what is being validated is the plumbing
and not the accuracy of the docking.

**Where the two ligands ended up** (measured on `complex.pdb` against the crystal, heavy atoms):

| | centroid displacement against the crystal | |
|---|---|---|
| MS4 vs T1B | **1.57 Å** | the acetyl-lysine pocket is reproduced |
| B11 vs T1E | **13.95 Å** | the second fragment landed at another point of the mouth |

The minimum MS4···B11 distance in the built complex is **2.826 Å**, and it is **MS4:N2···B11:O2**
(the next contact is 3.609 Å, C···N): it is a hydrogen bond, not a clash. That is,
**the set is still a set**: the two are in contact and in the same site, which is what this
validation needs. That B11 does not reproduce its crystallographic position is consistent with the
above (it is a fragment with **3** protein contacts, exposed to the solvent, and the search did not
converge): n = 1 system, it says nothing general about the accuracy of co-docking.

**The MD.** 1 replica × 2 ns, dt 2 fs, `ntwx=1000` → **1000 frames, one every 2 ps**; mini1
minimisation (CPU) → mini2/mini3 (GPU), heating and equilibration in 5 stretches of 100 ps with the
restraints 5 → 2 → 1 → 0.5 → 0 kcal/mol. **Why 2 ns and 1 replica and not the protocol's
50 ns × 3:** what is wanted here is not a binding result but that every branch of `analyze` should
have a real trajectory to measure on; 2 ns is the minimum that leaves n = 1000 frames for RMSD,
clustering and MM/GBSA. **No energy number from this run is a binding result** and it is not used as
one.


**Check 3 — the masks** (read from `TopoMap` on the real `baz2a_2lig.prmtop`;
protein `:1-105`, MS4 `:106`, B11 `:107`, solvent 7241 residues):

| mask | value | what it says |
|---|---|---|
| `mask_ligand_set` | `:106-107` | the **site** is detected around the set: **24 residues** at 5 Å |
| `mask_solute` | `:1-107` | **both** ligands are solute |
| `mask_strip` | `:Cl-,Na+,WAT` | the strip takes away solvent and box ions and **no ligand** |

The `analyze` log repeats it by itself: `generating the topology without solvent (:Cl-,Na+,WAT)`.

**Check 5 — with no analyte chosen, it really does abort.** `analyze --analyses all,mmgbsa` without
`--analyze-ligand` ended with **rc=2** (it is not a unit test: it is the run):

```
[analyze] this system has more than one ligand in the site (MS4, B11) and dist, hbonds, contacts,
mmgbsa measure ONE molecule: mdprep does not choose which one.
  Say it with one of these:
    --analyze-ligand MS4   (that molecule is the analyte; the others stay in the system and keep
                            their own RMSD and clustering)
    --analyze-ligand each    (each ligand on its own: ...)
    --exclude-ligand B11   (leave that one out of what is measured; it stays in the prmtop and in the MD)
  Or ask only for the analyses that already give one series per ligand: --analyses rmsd,rmsf,pca,cluster.
```

**Check 4 — `--analyze-ligand each`: two MM/GBSA in two folders.**

| folder | analyte | receptor | ΔG (kcal/mol) | SD | naive SEM | **block SEM** | effective n |
|---|---|---|---|---|---|---|---|
| `mmgbsa/` | MS4 `:106` | protein + **B11** `:107` | **−22.23** | 2.26 | 0.16 | **0.47** | ≈ 23 |
| `mmgbsa_B11/` | B11 `:107` | protein + **MS4** `:106` | **−15.38** | 3.14 | 0.22 | **0.57** | ≈ 30 |

n = **200 frames** (1 in every 5 of the 1000), igb=2, mbondi2, saltcon 0.150 M, 1 replica, ~1 min
15 s each. **The SEM to look at is the block one.** The naive one (SD/√200) assumes 200
independent samples and they are not: the MM/GBSA frames are 10 ps apart and block averaging over
the `energies_per_frame.csv` series gives g ≈ 8.6 (MS4) and ≈ 6.6 (B11), that is effective n
≈ 23 and ≈ 30 and an error **3 times** the naive one. The `convergence.within_replica` of the same
`summary.json` points the same way on the RMSD series (g = 22.0 for `ligando` and 61.8
for `ligando_B11`, `plateau: false`), so even those block SEMs are a **lower bound**. **The two numbers are not comparable with each other** (each one has a different receptor) and
mdprep says so in the log before computing them. The series are kept separate as they should be: the
files of the main one keep the historical names (`clust_lig.dat`, `rep1_contacts_res.dat`,
`rep1_hb_lig_don.dat`) and those of the other carry the resname (`clust_lig_B11.dat`,
`rep1_contacts_res_B11.dat`, `rep1_hb_lig_don_B11.dat`), with `clusters_lig/` and `clusters_lig_B11/`
separate.

**The `ante-MMPBSA.py` trap did not show up, and it is clear why:** `analysis/energy.py` already does
`rm -f` of `complex/receptor/ligand.prmtop` and of `complex_no_box.prmtop` before each
rebuild, and `_clean_mmgbsa` deletes the `_MMPBSA_*` and `reference.frc` of each `rep*/`. The two
runs also use different folders. The guard was there and **it is now really exercised**,
which is what was missing.

**Check 6 — `--exclude-ligand B11`:** it drops out of the site and of the restraint, and keeps RMSD
and clustering.

| | `--analyze-ligand each` | `--exclude-ligand B11` |
|---|---|---|
| `analytes` in `summary.json` | `['MS4', 'B11']` | **`['MS4']`** |
| `excluded_ligands` | `[]` | **`['B11']`** |
| site residues (5 Å) | **24** | **16** |
| RMSD of B11 (`ligando_B11`) | yes | **yes** |
| clustering of B11 (`clust_lig_B11*.dat`, `clusters_lig_B11/`) | yes | **yes** |
| contacts / H-bonds of B11 | yes | **no** (it is not an analyte) |
| MM/GBSA folders | `mmgbsa/` + `mmgbsa_B11/` | only `mmgbsa/` |
| `restraintmask` of `md-inputs` | `!:WAT,Na+,Cl-` | **`!:WAT,Na+,Cl-,B11`** (NEGATED mask: B11 ends up **without** a restraint) |

The **24 → 16 residues** of the site are the direct measure that the excluded ligand stopped
defining it. MS4's ΔG comes out **identical** in the two runs (−22.2262 kcal/mol): correct, because
excluding B11 changes **what is measured**, not the physics — B11 is still in the receptor because
it is still physically there.

**What the MD showed, and why it matters for the ΔG above.** Over the 1000 frames, RMSD
against the reference (heavy atoms, without fitting):

| | mean | SD | min. | max. | last frame |
|---|---|---|---|---|---|
| MS4 | **1.63 Å** | 0.46 | 0.47 | 3.56 | 0.92 |
| B11 | **6.98 Å** | 1.76 | 1.09 | 10.41 | 8.00 |

The 1000 frames **are not 1000 samples**: `analyze`'s own block averaging
(`convergence.within_replica.rep1`) gives g = 22.0 for `ligando` and g = 61.8 for
`ligando_B11`, that is effective n ≈ 45 and ≈ 16, with `plateau: false` in both.

**B11 leaves the site** in 2 ns; MS4 stays in the pocket. It is exactly the case that
`analyze` warns about before computing (*«before quoting that dG, look at the RMSD of B11: it is
part of the receptor, so if it LEAVES the site the receptor stops being the same from one frame to
the next and the dG mixes two states»*): the warning **fired and was justified**. The two ΔG in the
table are therefore verified plumbing output and **not** binding energies: with a receptor that
changes state during the trajectory, with n = 1 replica and 2 ns, they are not quotable as a result
and here they are not quoted as one.

**What this run does NOT say.** It is **one** system and **one** 2 ns replica. It does not measure
the accuracy of co-docking (the search for the set did not converge and B11 does not reproduce its
crystallographic position), it does not validate any ΔG, and it says nothing about
`--mmgbsa-extra-ligand ligand`, `--extra-lig-reactive`, `--n-lig-copies` with a set, or sets of
three or more ligands, which still have no real run.

**What came out of this: four findings, all four fixed and with a test.** From the run:
**F450** (there was no way to limit Vina's threads; the docking took ~14.6 of the 16 threads of
a shared machine) and **F451** (docking convergence was measured on the main ligand
alone). From the **scientific review** asked for before closing, which reviewed the fixes and not
the run: **F452** (the first fix of F451 averaged the RMSD over the set and went back to saying
CONVERGE when it did not: the criterion is now per ligand) and **F453** (`--dock-cpu` was lost in
`crossdock` and was silently ignored with the GPU engine). That two of the four come from reviewing
the fix and not the run is the strongest argument in favour of asking for the review.

**Where everything ended up:** the lab server, `$MDPREP_VALIDATION_BASE/f450/` (`run/` with the work dir, `run1.log`…`run4.log`,
`analysis_each/`, `analysis_excl/`); the code of the run in `$MDPREP_VALIDATION_BASE/f450/src`.
**Careful when re-reading it:** check 6b ran `md-inputs --exclude-ligand B11` **after**
the MD, so the `mini*/heat/eq*.in` in `run/` are **no longer** the ones that ran (only
`eq1.in.before_exclude` was backed up) and `state.json` was left with `--exclude-ligand B11` stuck
to it, which `validate` announces on re-entry. The ones that really ran are those in `run/rep1/`,
with `restraintmask='!:WAT,Na+,Cl-'`: B11 **was** restrained during heating and equilibration, so
its leaving the site is not an artefact of having removed its restraint.

### 12.26 First e2e of a TM protein in an asymmetric bilayer: the protocol was not equilibrating — the GPU station, 2026-12-06

System: 1AFO (chains A,B, with no cofactor and no ligand) in `POPC:CHL1//POPC:POPE:POPS`
`4:1//2:1:1`, 1 replica × 0.1 ns; n = 1 per variant (`~/e2e_membrana_asim/`).

| variant | result |
|---|---|
| `--membrane-lip-offset` 1.2 / 1.3 / 1.5 / 1.8 | all four systems with **the same 255 lipids** (107 POPC + 27 CHL1 in one leaflet, 61 POPC + 30 POPE + 30 POPS in the other) and **~11,000 waters**; PACKMOL box 106.3 → 159.7 Å in x/y (F510) |
| offset 1.5, nloop 20 | 1 pair < 1.5 Å (aborts at the F234 check) |
| offset 1.5, `--membrane-nloop 200` | packed with no pairs < 1.5 Å, worst 2.00 Å (F512) |
| offset 1.8, MD | restraints on `!:WAT,Na+,Cl-` (lipids included), `taup=0.2`: the box goes from 162.8 × 162.6 × 93.1 to 155.6 × 155.4 × 76.1 Å at eq3 (−18 % in z, −9 % in xy area) and pmemd.cuda stops with «Periodic box dimensions have changed too much» (F511) |

Reading: the offset dilutes (packmol-memgen's code counts lipids and water over the area without
enlarging it), and the equilibration was holding every lipid atom with a barostat 5 times faster
than the manual's default: the xy area could not relax and the box collapsed in z. What was
changed, with its source (bibliographic report of 2026-12-06: Amber tutorial 38, Lipid21,
Amber 26 manual, packmol-memgen's code from AmberTools 26), is in §5.30 and in ANALISIS
F510-F512 and F520-F526. **Not verified:** that the new protocol equilibrates this system; the e2e
has to be repeated with offset 1.0 (and `--membrane-nloop`/`--membrane-pbc` if the packing
leaves overlaps) and the box and the area per molecule of each leaflet measured along the
equilibration.

Local control of `--membrane-pbc` (WSL, AmberTools 26, packmol 21.0.1; patch of pure POPC
40 × 40 Å, with no protein; n = 1): with and without `--pbc` packmol-memgen runs with rc 0 (250 s and
271 s), both PDBs have 12,030 atoms and PACKMOL prints `ENDED WITHOUT PERFECT PACKING` in
both. With `--pbc` the `packmol.inp` has no `inside box` at all and does have a line
`pbc -20.00 -20.00 -40.50 20.00 20.00 40.50`, from which mdprep reads the box 40 × 40 × 81 Å.
Worst heavy contact between molecules **inside the cell** (without looking at periodic images):
1.82 Å without `--pbc` (21 pairs < 2 Å) and 1.67 Å with `--pbc` (102 pairs < 2 Å), zero pairs < 1.5 Å in
both; 24 + 24 molecules per leaflet, 66.7 Å²/molecule. It does not say that `--pbc` packs better or
worse: mdprep's check does not look at contacts across the edge, which is exactly what `--pbc`
takes care of. (F528: since then s09 repeats the check with the minimum image in the prmtop's box; this
control was not run again, so there is no periodic number.)
**Result with the new protocol + F545 (2026-12-07, the GPU station `sys_lo15n200`, offset 1.5, nloop 200,
1 replica × 2 ns, n = 1):** eq1-eq5 and the production go through with no NaN and no box aborts
(rc=0, mean T 300.0 K from eq2 onwards). But the box does not stabilise: x 135.4 → 102.3 Å at the end of eq5 and 93.5 Å at the end
of the production, with the xy area falling at −459 Å²/ns in the second half. Area per molecule in that
half: 74.0 ± 0.7 Å² (PC/PE/PS leaflet, 120 lipids) and 66.7 ± 0.6 Å² (PC/CHL leaflet, 133), sd of 4 blocks;
**they are not equilibrium values**. It remains as F546: it still has to be repeated with the less dilute packing
`sys_lo12n200` (PACKMOL 105.2 Å, worst contact 1.97 Å) and whether the area reaches a plateau measured.
**Second point (2026-12-07, `sys_lo12n200`: offset 1.2, nloop 200, PACKMOL box 105.2 Å; same
protocol, code = main 6b059e4, 1 replica × 2 ns, n = 1):** rc=0 (MD + analyze). Lipids: 59 PC + 30 PE +
30 PS = 119 and 105 PC + 26 CHL = 131. Box x: 109.1 (start of eq1) → 90.4 (end of eq5) → 89.1 Å (end of the
production). Second half of the production (500 frames, sd of 4 blocks): 66.7 ± 0.2 Å² (PC/PE/PS leaflet)
and 60.6 ± 0.2 Å² (PC/CHL leaflet); area slope −138 Å²/ns (≈ −1.7 %/ns), against −459 Å²/ns with
offset 1.5. The less dilute packing shortens the compression but **does not reach a plateau in 2 ns either**, in
line with what is published (5 ns of NPT in tutorial 38; 100 ns of equilibration in Lipid21; "100+ ns" for
mixtures in LiveCoMS). The values are still not equilibrium ones.
**Third point (2026-12-07/08, the same `sys_lo12n200`, with F566's bilayer stage and F567's check;
1 replica, 5 ns eq6 + 2 ns, n = 1):** rc=0. xy area 8141 → 7888 Å² along eq6 and 7825 Å² at the end
of the production; slope in the production −27.8 Å²/ns (−0.35 %/ns) against −138 without eq6 (n = 1 each).
F567 gives `undetermined` in both windows (eq6 z = 0.74; production z = −1.96): there is no demonstrated plateau.
Area per molecule in the production: 66.0 ± 0.1 Å² (PC/PE/PS) and 60.0 ± 0.1 Å² (PC/CHL), an upper bound because
it includes the protein's cross-section. Detail in ANALISIS F566/F567 (real e2e).
**Fourth point (2026-12-17, F568: counting by equal areas, SA):** `sys_sa_lo12` (the GPU station, `--membrane-count
106:27//59:30:30`, offset 1.2, nloop 200), 3 replicas × (eq6 100 ns + 100 ns), rc=0, with no aborts and no flip-flop of
cholesterol. xy area of the production 7314 ± 115 Å² (mean ± sd, n = 3). APM net of the protein's cross-section measured on
the same trajectory: PC/PE/PS 57.62 ± 0.63 Å² (1.003 of its symmetric bilayer) and PC/CHL 50.62 ± 0.56 Å² (0.950). Only the
difference between leaflets is interpretable (the two ratios share a bias of ~2-3 %): −5.3 ± 2.1 %, conditional on the
orientation of the protein in this packing. The SA counting used the A_p of another packing with another orientation (F810);
with its own A_p the SA gives 126 ± 3 PC/CHL, not 133 (one fixed-point step). F567: 2 of 3 replicas with area drift in
opposite directions (slow mode, τ_int 5-11 ns). The packmol-memgen baseline (`--membrane-ratio`, the lab server, n = 1) came out with 106:27//60:30:30,
one POPC more than the SA, so it does not separate the recipes; moreover the counts of `--membrane-ratio` change between packings
with the same flags (F811). Detail and a per-replica table in ANALISIS «F568, harvest of the SA system».

### 12.27 The three multi-ligand routes that still had no real run: `--mmgbsa-extra-ligand ligand`, `--extra-lig-reactive`, `--unrestrained-ligand` — the lab server, 2026-12-06

§12.25 left four things noted as «no real run» (STATUS, «What is missing» 4). Here the first
three are run against real AmberTools/pmemd and the fourth is documented as a **negative search**.
All on the lab server, conda env `mdprep`, `pmemd.cuda` from `~/amber26/amber.sh`, a ceiling of 12 threads
(`--dock-cpu 6 --resp-cores 6`, `OMP_NUM_THREADS=6`), our own code in `$MDPREP_VALIDATION_BASE/f500/code`
(`PYTHONPATH`), nothing of `~/mdprep` touched. **None of these runs is a binding or a
catalysis result**: they are n = 1 (or n = 3 replicas of 2 ns) and what is validated is the plumbing.

#### (a) `--mmgbsa-extra-ligand ligand`: the set as a single analyte

**The §12.25 trajectory was reused** (7B7G, BAZ2A + MS4 + B11, 1 replica × 2 ns, 1000 frames),
copied to `$MDPREP_VALIDATION_BASE/f500/a_mmgbsa_set/run` (the `md.nc` is the same file, 280,696,816 bytes).
MM/GBSA with `--mmgbsa-interval 5` (200 frames), igb=2, mbondi2 radii, saltcon 0.150 M.

| analyte | receptor | ΔG (kcal/mol) | block sem | g |
|---|---|---|---|---|
| **the set** (`--mmgbsa-extra-ligand ligand`) | protein alone | **−37.320** | 0.732 | 6.21 |
| **MS4** (`--analyze-ligand MS4`, default) | protein + B11 | **−22.226** | 0.354 | 4.88 |
| **B11** (`--analyze-ligand each`) | protein + MS4 | **−15.384** | 0.515 | 5.37 |

All three came out with rc=0. The sum of the bottom two (−37.610) and the top one (−37.320) differ
by 0.29 kcal/mol, but **that is not a consistency check**: they are different analytes with
different receptors and `analyze` itself warns that there is no published per-molecule
decomposition; the agreement is to be expected only because the complex's solvation term is the same
in the two partitions, and it is not used as a validation of anything.

The `--analyze-ligand each` + `--mmgbsa-extra-ligand ligand` guard aborted with **rc=2** as it is
designed to («they are different analytes and mdprep does not merge them»).

**What came out of this: F500**, found by this run and not by the tests. The block error and
the plateau warning were computed on the **wrong** table of MMPBSA.py's per-frame CSV
(AmberTools 26 titles the complex's column `DELTA TOTAL`, which the reader did not recognise, and it
kept the last table with an exact `TOTAL` column: the **LIGAND's**). Measured: the set's sem went
from 0.564 to 0.732 (g 1.53 → 6.21) and MS4's from 0.261 to 0.354 (g 1.10 → 4.88); the plateau
became `false` with its warning. That is: the error reported was **optimistic** and the per-frame
mean was not that of the ΔG (−65.24 against −22.226).

#### (b) `--extra-lig-reactive`: the reactive distance of the extra ligand, on 1RA2

**The system: 1RA2** (*E. coli* DHFR with **NADP+ and folate**, 1.60 Å, chain A, 159 residues).
Here the `--smiles` ligand is **methanol** (`CO`, resname `MOH`), which is a **declared plumbing
probe**: *a* main ligand is needed so that the **extra** ligand is the one that decides the
pose (F328), and the most innocuous molecule possible was chosen. Nothing is claimed about methanol in DHFR.

- **Folate with charge −2**: the glutamate's two carboxylates are deprotonated at pH 7.4. The
  source is a **transfer**: the measured pKa of methotrexate's carboxylates (α 3.36,
  γ 4.70; Poe, *J. Biol. Chem.* **252** (1977) 3724-8, PMID 16913) onto the same glutamyl
  fragment. **Nothing is claimed about the population of the N3-H lactam** of the pterin ring: the
  SMILES uses the neutral lactam form, which is the CCD's, and that choice carries no measurement of its own.
- **The folate's reactive atom**: **`FOL@C3`** was declared, which is the name that the GAFF2 `.lib`
  gives to the **pterin's C7** (it was identified by reading the mol2 and the connectivity, not from
  memory: `b_find_c7.py`). **C7 is used only as a reproducible geometric reference**, not as a
  hydride acceptor: in the physiological DHF → THF reduction the hydride goes to the **C6** and the
  proton to the N5 (Deng, Callender & Howell, *J. Biol. Chem.* **276** (2001) 48956-60, PMID 11679579,
  doi 10.1074/jbc.M105107200), and 1RA2 has **folate**, not DHF. What is validated here is that the
  distance the user asks for is measured, stored and recovered; not the chemistry of the reaction.
- **Declared mixture of force fields**: the protein goes with ff14SB and the cofactor with the
  published package `nadp-ryde`, fitted by Ryde on **ff94**. It is the same mixture the project
  already uses elsewhere and it is not corrected here: it is stated.

**Docking of the set: it did NOT converge, and that is said.** Three independent Vina runs
(`preset publication`, exh=32, 20 poses, seed 42): the top poses differ by up to **15.316 Å**
(`DOES NOT CONVERGE`, 1/3 runs in agreement). Looking per ligand, the one that goes wandering is the
**methanol** (14.463 / 15.316 Å) and the folate does reproduce (1.288 / 1.199 Å). It was foreseeable with a
probe of 6 atoms in a 24 Å box, and it is exactly what F451/F452 put there so that it would be
seen. **Nothing from this run is used as a predicted pose.**

**`placepose --select-by distance` without `--lig-reactive`:** the log says
`--select-by distance measures the reactive atom of the EXTRA ligand FOL`, and it chose
`pose #6 | affinity=-9.51 | reactive_dist=3.26 A`. In the crystal, d(NAP C4N … FOL C7) = **3.213 Å**
(measured on 1RA2, chain A). That the chosen pose falls within 0.05 Å of the crystal's is a **single
datum (n = 1)** about a cofactor that is part of the rigid receptor and whose position comes from the crystal:
it is not a measure of predictive power.

Assembled system: **34,698 atoms**, net charge 0, NPD=1 / MOH=1 / FOL=1, WAT=10,669, Na+=45, Cl−=29,
salt 150.86 mM (150 asked for). MD: 1 replica × 2 ns.

**`analyze` without repeating the flag on the console** (the test of F422/F423): it recovered
`FOL@C3` from `state.json` and measured

- **d_C4N_C3_FOL = 3.60 ± 0.23 Å (n = 1000 frames), 94.8 % of the time below the NAC cut-off of
  4.0 Å**;
- RMSD of FOL 0.96 ± 0.15 Å (max 1.56): it stayed;
- RMSD of MOH, mean **24.2 Å**, max 43.2 Å: it left, with the dissociation warning;
- `site-check`: **MOH `left`** (from 4 contact residues to 0) and **FOL in the site** (18 → 18).

That `left` of the methanol is the **first true positive of F461 on a real pocket**, and it is
confirmed independently by the RMSD series of the same ligand.

**What came out of this: F501, F502, F503 and F504.** The first run died at the **second pass of
tleap**, after the docking and 7 min 23 s of RESP, with 25 lines of
`Atom .R<NPD 160>.A<O5B 76> does not have a type`: `assemble` was writing the crystal's names as
if they were those of Ryde's NPD unit because the package **brought no atom map** (F502) and **nobody
checked it beforehand** (F501). The scientific review later found two defects in that same
fix (F503): the guard looked in **one direction only** —a short map would have let tleap
**invent** the 2'-phosphate without `validate` noticing— and the `.prep` reader truncated the unit
when an atom used the topological type `4`. F504 is the re-entry: `state.py` stores the arguments
with `str()`, so a repeatable flag comes back as the **text** `'["FOL@C3"]'`, and `analyze` was aborting
with rc=2 saying that `'["FOL'` was none of the ligands.

#### (c) `--unrestrained-ligand`: where that ligand ends up

Two twin systems on the 7B7G of §12.25, **3 replicas × 2 ns** each, identical except for the
restraint:

| | flag | `restraintmask` of `eq*.in` |
|---|---|---|
| `c_free` | `--unrestrained-ligand B11` | `!:WAT,Na+,Cl-,B11` |
| `c_ctrl` | `--unrestrained-ligand none` | `!:WAT,Na+,Cl-` |

The verdict of `site-check` (F461: contacts at 4.5 Å of the `inpcrd` against the last `eqN.rst`, that is
**before the production**):

- `c_free`: «**LEFT THE SITE** before production started: B11 in **1 of 3** replica(s)».
- `c_ctrl`: «every ligand stayed in the site» in all 3.

**Independent measurement, made outside mdprep** (`mide_b11.py`: cpptraj over the concatenated
history heat+eq+md, 1600 frames, one every 2 ps; distance between B11's centroid and the
centroid of the 11 residues that touched it at 4.5 Å in the `inpcrd`). The equilibration ends at
frame **600**; from there on it is production.

> **Careful when re-reading the log**: `mide_b11.py` prints «one every 2 ps» for all the frames and
> that is **false for the first 600**. Read from the `.in` files that ran: heating 100 ps with
> `ntwx=500` (= 1 ps per frame, 100 frames), `eq1`…`eq5` 100 ps each with `ntwx=500` (= 1 ps, 500
> frames) and production 2000 ps with `ntwx=1000` (= 2 ps, 1000 frames). Total 1600. The **frame
> number** and the cut at 600 that the table uses are correct; the picoseconds that the script
> prints are not. Below they go recalculated.

| | initial d | final d | max d | mean ± sd | first frame > 10 Å |
|---|---|---|---|---|---|
| `c_free` rep1 | 5.10 | 10.19 | 16.57 | 11.41 ± 2.74 | **326 → equilibration (eq3, 326 ps)** |
| `c_free` rep2 | 5.15 | 10.97 | 11.64 | 7.51 ± 1.72 | 1092 → production (984 ps of MD) |
| `c_free` rep3 | 5.57 | 4.97 | 7.09 | 5.14 ± 0.58 | never |
| `c_ctrl` rep1 | 4.62 | 9.87 | 11.67 | 7.50 ± 2.45 | 743 → production (286 ps of MD) |
| `c_ctrl` rep2 | 4.61 | 11.04 | 11.85 | 7.40 ± 2.76 | 873 → production (546 ps of MD) |
| `c_ctrl` rep3 | 4.64 | 9.82 | 14.29 | 7.73 ± 3.04 | 971 → production (742 ps of MD) |

**The F461 check tells the truth, and says exactly what it promises.** The only replica where B11
moves away **during the equilibration** is `c_free` rep1 (frame 326), and it is the only one the check flags.
In `c_ctrl` all three move away **after** frame 600, that is in production, where there are no
longer restraints anywhere: the check —which only compares `inpcrd` against the last `.rst`— is right to
say «it stayed», because **it is being asked about the equilibration, not about the production**. It is a
limitation by design and the text of the warning already states it («before production started»).

Practical consequence, with n = 3 per arm: **taking the restraint off the ligand brings its departure forward**
(1/3 replicas left before the production started, against 0/3 in the control) and **widens the
spread** (RMSD of B11 per replica 11.09 / 5.51 / 5.51 Å in `c_free` against 6.98 / 7.04 / 7.96 in
`c_ctrl`). With n = 3 and 2 ns nothing more than that is claimed. B11 is a **fragment** stacked at the mouth of the
pocket (§12.25): that it comes unstuck in 2 ns is no surprise and **is not a result about the molecule**.

#### (d) A set of 3+ ligands: **negative** search, documented

The criterion of §12.25 (the same site **measured**: distance between ligands and shared contact
residues, discarding alternative occupancies) **was met by no entry found**.
A sweep of the RCSB API: 9424 entries of ≤ 300 residues → 2175 with no phosphorus and no metals → 84 with
≥ 3 organic entities of 90-400 Da → **11 measured in the downloaded structure**. Discards:

- **1GP5** (the best candidate): it has a **catalytic Fe at 2.31 Å**, two of the three «ligands» are
  **the same molecule** and it is 356 residues.
- **5MB0, 7AXI, 6HOP, 3CBG, 4FIK, 5P9N**: alternative conformers or partial occupancies of the same
  site, not three molecules that coexist.
- **COMT series**: the ligands are 11.9-12.2 Å from each other. They are different sites.
- **6RGW, 8OZ1**: bonded **covalently** to the protein.
- **5N8T**: the «three ligands» are residues of one and the same peptide.

It remains unrun, and **it is not forced**: an invented set of three would not test the plumbing on a
real site, which is what §12.25 demands. What is covered by unit tests is the path of
N ligands in `multilig.py`; what is missing is the real system to run it on.

**Where everything ended up (the lab server):** `$MDPREP_VALIDATION_BASE/f500/` — `a_mmgbsa_set/` (a), `b_dhfr/` (b),
`c_free/` and `c_ctrl/` (c), the scripts `common.sh`, `a_set.sh`, `a_each.sh`, `b_prep.sh`,
`b_rest*.sh`, `c_run.sh`, `c_check.sh`, `mide_b11.py` and their logs `*.log` (all of them end in `rc=`),
and the code of the run in `$MDPREP_VALIDATION_BASE/f500/code`.


## 13. Known risks and technical debt

**The detailed, audited list lives in [`ANALISIS.md`](ANALISIS.md)**: every
finding with its evidence, reproduction and fix.

**Status (2026-10-17): F1–F112 closed.** F78 (bicovalent cofactors) is
verified with `--am1bcc` and with RESP (2026-10-13, see ANALISIS.md). The rest is scope (§13.1). The table below summarises the
findings of greatest severity and what closed them.

| ID | Sev. | Finding |
|----|------|----------|
| F1 | P0 | ~~`placepose` discards the docked conformation~~ — **fixed** (it writes the pose's coordinates) |
| F2 | P0 | ~~`is_apo()` only looks at the flags~~ — **fixed** (`context.has_cofactor`) |
| F3 | P0 | ~~`environment.yml` with `pip: -e .`~~ — **fixed** |
| F4 | P1 | ~~`_parse_seeds` can duplicate seeds~~ — **fixed** |
| F5 | P1 | ~~HETATM discarded without warning~~ — **fixed**: `--keep-ions` (12-6-4), `--keep-waters`, bonded sites from the packages that ship (§5.20) and MCPB.py (§5.25); metal detection also by **element**, and `param` does not auto-parameterise a cofactor with a metal. Heme b is built bonded (§5.27); the Fe2S2/Fe3S4 clusters, which used to abort (§13.1), have packages derived here since F260 (§5.33) |
| F6 | P1 | ~~No chain-gap detection~~ — **fixed** (`--on-gaps`) |
| F7 | P1 | ~~`--skip-existing` compares neither hashes nor arguments~~ — **fixed** |
| F8 | P1 | ~~`pdbio` ignores altLoc and iCode~~ — **fixed** |
| F9 | P1 | ~~Nobody checks that the ligand fits in the box~~ — **fixed** |
| F10 | P1 | ~~`--n-lig-copies > 1` writes overlapping copies~~ — **fixed** |
| F11–F16 | P2 | ~~Library without versioning; PDBQT receptor only with Open Babel; Vina output outside the log; `temp0=310`; no CI; UX details~~ — **all fixed** |
| F38 | P0 | ~~A modified amino acid of the chain was discarded and left a gap in the active site~~ — **fixed** (`modres.py`; it is never discarded silently) |
| F39 | P0 | ~~`parmchk2`'s `frcmod` redefined the peptide bond of the whole protein~~ — **fixed** (the pure ff14SB terms are filtered out) |
| F40 | P1 | ~~The ACE/NME caps typed `CT` made tleap abort~~ — **fixed** (`CX`, the neighbour's real CA) |
| F56 | P0 | ~~The disulfide bridges never reached the topology (tleap does not join them on its own; 0 S-S bonds)~~ — **fixed** (`bonds.py`: `protonate` records them, `tleap` emits `bond`, `validate` aborts if any is missing) |
| F57 | P0 | ~~`pdbio` did not write the insertion code: 52 and 52A were merged and pdb2pqr died~~ — **fixed** (antibodies and serine proteases now pass; verified with 12E8) |
| F58 | P0 | ~~The `--keep-waters` waters that the ligand displaces were left overlapping (tleap does not relocate them; 3KS3 started at 1e8 kcal/mol)~~ — **fixed** (`assemble` removes them if the O ends up < 2.2 Å from the ligand) |
| F59 | P1 | ~~`--reaction` measured against ALL the copies of the catalytic residue ('SER@OG' without a number)~~ — **fixed** (it goes as `:N@ATOM` with its number from the prmtop) |
| F60 | P0 | ~~An NMR PDB came in with all its models superimposed~~ — **fixed** (the first one is read and a warning is given) |
| F61 | P2 | ~~The altLoc was chosen by order and not by occupancy~~ — **fixed** (per residue, highest mean occupancy) |
| F62 | P1 | ~~Chain names of 2+ characters were merged in the PDB~~ — **fixed** (`separate` stops and suggests `gemmi convert --shorten`) |
| F41 | P1 | ~~`HIP` is phosphohistidine in the CCD and His+ in AMBER~~ — **fixed** (with P: phospho-His, it is renamed to H2D/H2E before pdb2pqr; without P and in the chain: it comes in as HIS, it is no longer discarded — 2026-09-30) |
| F42 | P1 | ~~The reactive atom of `--reaction` was resolved after centring the box~~ — **fixed** (two-phase resolution) |
| F43 | P0 | ~~The CCD's fixed tautomer made an N-substituted imidazole come out as imidazolium~~ — **fixed** (`shift_tautomer`; it gave charge −1 instead of −2) |
| F44 | P1 | ~~The charges of a large adduct were computed at a gas-phase minimum with the phosphates folded~~ — **fixed** (single point on the crystal geometry from 90 atoms upwards) |
| F46 | P0 | ~~Re-entering with `--from` lost the arguments of the previous stages~~ — **fixed** (`_heredar_args`; it cost 26 h of GPU in the 3ZDN modes) |
| F47 | P0 | ~~`validate` did not look at whether the topology had impossible covalent bonds~~ — **fixed** (it aborts with bonds > 2.5 Å; it is the barrier that was missing) |
| F48 | P0 | ~~`md-inputs` did not record `--ntwprt` or `--chunk-ns` in `state.json`~~ — **fixed** (without them the trajectory weighs ~324 GB and the production is a single block; a test derives the list from the source) |
| F49 | P0 | ~~F46's inheritance returned strings: `--replicas "3"` made `md-inputs` abort~~ — **fixed** (`_destipar` uses the `type` that the parser declares) |
| F50 | P1 | ~~F46's inheritance skipped the booleans and lost `--hmr`~~ — **fixed** (a `store_true` at `False` means "they did not pass it", just like `None`) |
| F45 | P2 | ~~Four citations in `covalent.py` written without verification~~ — **fixed** (only the verified one remains; two tests require a DOI and that no key is left dangling) |
| F17 | P0 | ~~`run_script` with a relative path~~ — **fixed** (it broke `param`/`tleap`/`validate`) |
| F18 | P0 | ~~Duplicated CONECT → antechamber types everything sp3~~ — **fixed** (`flavor=8`) |
| F19 | P0 | ~~`placepose` loaded 1 of 20 poses~~ — **fixed** (the productive criterion was not operating) |
| F20 | P1 | ~~RDKit does not read antechamber's `.mol2`~~ — **fixed** |
| F21 | P1 | ~~`fpocket` is no longer in bioconda~~ — **fixed** (conda-forge) |
| F22 | P0 | ~~antechamber cannot deduce a cofactor's chemistry from a PDB~~ — **fixed** (bond orders from the mmCIF's `_chem_comp_bond`) |
| F23 | P1 | ~~The AM1-BCC charges do not add up to the exact formal charge~~ — **fixed** |
| F24 | P1 | ~~`validate` looked for the cofactor with the fixed resname `NPH`~~ — **fixed** |
| F66 | P0 | ~~PDBFixer's loop brought in D amino acids and cis peptides, and nothing checked it~~ — **fixed** (refined with OpenMM in `loops.py`; `validate` aborts with D or overlaps) |
| F73 | P0 | ~~A standalone stage (`mdprep md-inputs -o SIS`) did not inherit the saved arguments~~ — **fixed** (every stage subcommand goes through `_heredar_args`) |

Verified **not** to be failures: the salt ~0.8 mM above the one requested (it
is the replacement of waters by ions, covered by the protocol's
149.9–151.6 mM range); fpocket's rank↔file mapping; `md.in` without `ig`;
the box computed on the structure without H; the orchestrator's handling of
`-ref` and `CLEAN`.

### 13.1 Missing functionality (scope, not a failure)

~~Membrane systems~~ (**done on 2026-11-20**, §5.30) · **automatic** bonded
model of clusters (Fe2S2,
Fe3S4: code done, `--fes-state`; all four harvested: fe2s2-ox, fe3s4-ox, fe3s4-red and fe2s2-red, §5.33), heme c (code done, through MCPB.py, §5.27 bis;
the QM of 1HRC is running) and hemes with a ligand on the Fe: these last ones go with `mdprep mcpb` and
an input written by hand (heme b is already automatic, §5.27) ·
bicovalents with a second residue that is neither Cys nor His (there are no cases without
a metal in the PDB, §5.16/F125) · ~~doubly linked bilins (Cys + Cys)~~
(**done on 2026-11-27**, §5.16: catalogue, addition rule, `--bilin-state` and
deterministic partition; CYC, BLA and M1V are still out, and an uncatalogued
link on an isolated double bond now aborts instead of passing, F437) ·
~~flexible
side-chain docking~~ (**done on 2026-11-23**, §5.34) ·
~~real multi-ligand~~ (**done on 2026-11-23**, §5.35; what it said here —«the extra ligand is still
left out of the masks of `analyze`/`md-inputs`, of `--select-by distance` and of the parameter
library»— was **false since F325/F326/F328**: measured on 2026-11-26, F423. The extra ligand has
its RMSD series and its clustering, the site is detected around the whole set, the restraintmask of
the equilibration holds it and the `ntwprt` cut falls after it. What was really missing was
**choosing**: F420-F422 add `--analyze-ligand` (which one is measured, or `each` for the two separately)
and `--exclude-ligand` (which one is left out of what is measured, without leaving the system); since F446 the
physics of the equilibration is a separate flag, `--unrestrained-ligand`) ·
~~custom restraints~~ (**done on 2026-11-23**, §5.31: distance, angle and
torsion; **the group/centre-of-mass ones too, since 2026-11-26**, F415: `com(MASK)` →
`iat < 0` + `igr`, with the support of `igr` in pmemd.cuda declared as NOT verified).

---

## 14. Roadmap

What is done, with dates, is in §15. What follows, in order of value:

1. **3ZDN binding modes** (`3ZDN_{RR,SS}_loopv2_m{1,2,3}`): reading decided in
   §12.15 bis. d(H6···N5) separates the modes and agrees with the experiment, without giving a
   ΔΔG‡; it is a case of software validation. **Closed on 2026-11-12:** the project
   approved the MANUAL block "How to choose the reactive pair".
2. Scope of §13.1: heme b is done (§5.27). Through MCPB, 1A6K reached `validate` and
   was minimised on 2026-11-14. **The membrane systems are done (§5.30, 2026-11-20).**
   What follows, with what was found out on 2026-11-20 so as not to find it out again:

   - **Automatic Fe2S2 / Fe3S4 clusters — NO LONGER BLOCKED BY SOURCE; BEING
     DERIVED (2026-11-23, §5.33, F260/F261).** With the paper and its SI in hand
     (`papers/`): what is published is NOT enough (only Kr/r_eq Fe–S, types and charge
     of the Fe; neither sulfide/Cys charges, nor angles, nor LJ), so they are derived with
     MCPB.py + Psi4 in broken symmetry (authorised by the project). The code
     (`--fes-state`) is there; the four packages exist once their QM finishes and they are
     harvested (STATUS.md). What follows is the text of 2026-11-20, which **was
     wrong** in saying that "the parameters exist" complete (F261). The parameters
     exist and are from the same work that we already use for the Fe4S4: Carvalho & Swart
     derive [Fe2S2(SCH3)4]²⁺/⁺, [Fe3S4(SCH3)3]⁺/⁰ and [Fe4S4(SCH3)4]²⁺/⁺, oxidised and
     reduced (doi 10.1021/ci400718m, confirmed in the PubMed abstract). But the
     AMBER Parameter Database from which the Fe4S4 package was downloaded
     (`http://amber.manchester.ac.uk/cof/`) **does not respond**: the DNS resolves to
     130.88.97.216 and port 80 times out, tried from the GPU station and from another network
     route. R.E.DD.B. (`upjv.q4md-forcefieldtools.org/REDDB/`) **does not have them**: it is of
     RESP charges of organic molecules and fragments; the index, the gallery
     and the cofactor projects were reviewed, and there is no Fe-S nor heme c (the search engine could
     not be used, so the review was not exhaustive). **Parameters are not invented:**
     either the site comes back, or they are taken from the paper's supplementary material, or they are
     derived with MCPB.py + Psi4, which is the path that mdprep already has running (§5.25).
   - **Flexible side-chain docking — DONE on 2026-11-23 (§5.34).** Everything that
     follows was confirmed on implementing it. Meeko
     0.7.1 brings `mk_prepare_receptor.py` with `-f "A:45,B:23"`, which writes
     `<base>_rigid.pdbqt` and `<base>_flex.pdbqt`; and the Vina 1.2.7 API accepts
     `set_receptor(rigid_pdbqt_filename, flex_pdbqt_filename)`. **The real obstacle is
     not the API:** today the receptor is built by `obabel -xr`, and the whole validation of
     the project (Astex, 58.1 %) is measured with THAT receptor. Moving to Meeko would change the
     receptor of every docking, so the flexible path has to coexist with
     the rigid one without touching it, and that confuses «flexibility» with «receptor
     preparation» in any comparison: it has to be said. Besides, Meeko templates standard
     residues: the cofactor, the metals and the waters that mdprep puts into the receptor
     would need `--add_templates` or to abort with the reason.
   - **Real multi-ligand — DONE on 2026-11-23 (§5.35).**
     1.2.7's `Vina.set_ligand_from_file` accepts **a list** of PDBQT, which is genuine
     simultaneous docking (it is not the same as `--n-lig-copies`, which are copies of the
     same ligand, nor as `pool`/`crossdock`, which are separate runs). It touches
     `ligprep` (several SMILES), `dock`, `placepose`, `param` (parameterise each one),
     `assemble`, `tleap` and `validate`.
   - **Heme c — code done on 2026-11-23 (§5.27 bis), QM of 1HRC running.** There is no
     published package that is complete, free and documented (review in the README of
     `cofactors/published/metal/`); it goes through MCPB.py + Psi4 with the whole Cys (CYX) and
     the SG–CAB/CAC bonds declared in tleap (F78's partition).
     Project decision pending: whether the `HEH` of `conste.lib` (Crespo + Henriques,
     bis-His only) is worth the conversion into a package like the 4ZF6 one.
3. **Validation tests that are missing** (audit of 2026-10-17). Each one is reported with its n
   and its uncertainty.
   - *The ones that detect defects of the F102-F108 kind (cheap):* fault injection per stage on
     the GPU station (empty frcmod, wrong charge, invalid SMILES, gap, missing H), requiring
     rc ≠ 0 and a message that names the cause (F103 showed up that way); re-entry and idempotence (each
     stage twice, and after changing an input); every option that the CLI offers (`--sf`,
     `--water`, `--ion-model`, `--box-shape`, `--thermostat`, `export` formats) run end
     to end on a small system (F102 and F108 were options that nobody had run).
     **Done on 2026-10-17** with `tools/validation/cli_battery.sh` (crambin + ethanol and 1CA2
     with Zn, up to pmemd with `humo.sh`): F109-F112 came out of it.
   - *Physical consistency:* single-point energy, term by term, against a topology
     built by hand with tleap (a standard Amber tutorial); the same comparison between AMBER,
     OpenMM and GROMACS (without metals) for the export; reproducibility between the GPU station and the lab server (same
     prmtop and same docking with seed 42). **Done on 2026-11-11** (1CRN + ethanol, n = 1): mdprep's
     topology and the one from tleap by hand are identical (0.0000 kcal/mol per term); OpenMM
     reads the prmtop and the exported .top the same; Vina is deterministic per machine but not between
     the GPU station and the lab server (pose 1 at 0.084 Å). Scripts in `tools/validation/`.
   - *Scientific validation:* redocking against crystal ligands on a public set of complexes
     (today the only real `redock` is against 3ZDN's own pose 1, 0.00 Å by construction);
     Zn²⁺/Ca²⁺/Mg²⁺ in water with mdprep's preparation, `126` against `1264`, compared with the
     ion-O distances and coordination numbers published by Li and Merz; MD of the systems of the
     metals campaign (1CLL, 1CA2, 4AZU), which today only reach `validate`; our own RESP charges
     against the published ones of more cofactors from `cofactors/published/` (today only NADPH against Ryde).
     **Done on 2026-11-11:** ions in water (3 replicas per case; IOD within ~0.01 Å of Li/Merz
     with 126 and with 1264) and redocking on the Astex Diverse Set (n = 18, top-1 72.2 % [49.1; 87.5],
     best-of-20 94.4 %; recalculated by F144: n = 17, top-1 76.5 % [52.7; 90.4]). **Done on 2026-11-12:** RESP against published ones (FADH⁻ withdrawn, F119), Astex
     with a 25 Å box and PoseBusters (n = 76, top-1 56.6 % [45.4; 67.1]; published Vina 56 %; recalculated by F144: n = 74, top-1 58.1 % [46.7; 68.7])
     and the MD of 1CLL and 4AZU (§12.16: the Ca hold; the Cu shell of 4AZU contracts with 12-6).
     **Done on 2026-11-13:** 1CA2 with F114 (§12.16: prepared with 12-6 and without the site water, His94/His119
     leave and Glu106/Thr199 come in; the control with `--keep-waters site` and ZAFF is missing) and P1, physics of the
     integrator (§12.17: HMR 4 fs is equivalent to ~+7 K configurational; P9 in the queue) and P3 on 3ZDN
     (F139). **Done on 2026-11-13/14:** P6, MM/GBSA ranking of 12 p38α ligands (§12.18: with no
     detectable ranking, not conclusive with n = 12: Kendall τ-b 0.061 [−0.475; 0.574]; the means do
     resolve from each other and their order is stable when resampling replicas, τ-b against itself 0.818
     [0.636; 0.939], so the noise between replicas does not explain the null τ) and P7, ubiquitin and GB3 against ³J and S² (§12.18: S² RMSD 0.045 ± 0.005 with a window of
     5 ns, n = 3 replicas; ³J RMSD 1.40 and 1.06 Hz in ubiquitin and 0.95-0.96 in GB3, against a static
     floor of 0.744 Hz that no Karplus fit brings down; the 0.53 of Wang & Bax is the mean absolute
     error over n = 60, **F164** closed).
     **Done on 2026-11-14/16:** P9 (§12.17: the floor of the NVE is not moved by the precision nor by SHAKE,
     somewhat by `dsum_tol`; the shift of `--hmr` is from the 4 fs step with the default Langevin, not from
     HMR, and `ischeme=1` removes it, ≈ 0 within ~1 K because of a box confounder; no default changed) and
     the metal controls (§12.16: 1CA2 starting with its water without a restraint loses His94 and His119
     in 3/3 replicas; 4AZU with MCPB reproduces the QM, Cu-S 2.15 against the crystal's 2.27 and 1.82 with 12-6;
     **F185**, **F186**). **Done on 2026-11-17:** ZAFF in 1CA2 (`P9z_11b`, after F180; §12.16: with the
     bonded package the site stays stable in 3/3 replicas and with no extra waters at ≤ 2.4 Å from the Zn; it is not
     separated which part of the package decides it; positive control of the protocol, ZAFF 6 comes from 1CA2).

Detail and concrete fixes in [`ANALISIS.md`](ANALISIS.md).

---

## 15. Project history

| Date | Milestone |
|-------|------|
| 2026-07-08 | Initial construction: 11 stages, preflight, typed errors, logging, `state.json`, `--center-on {cofactor,ligand,xyz}`, tee-streaming |
| 2026-09-08 | `mdprep install`/`doctor` with a single inventory; **fpocket** + complete apo mode; multi-cavity docking; parameter library (parameterise only once); placeholder guard; fix of the acceptance suite's import; complete apo example in the README; this document |
| 2026-09-09 | **First real run** on the GPU station (5G6R holo + apo, MD on GPU): `mdprep install` validated against real conda and F17–F21 found and fixed with tests (§12.1) |
| 2026-09-09 (cont.) | **Automatic cofactor parameterisation** (§5.6) with the mmCIF's bond orders, and closure of **all** the open findings: F1, F6–F16, F22–F24. Complete holo up to MD without Ryde's parameters. CI and 110 tests |
| 2026-09-11 | Extension of 5 features: docking presets with convergence, `mdprep analyze`, configurable protonation and salt, cofactor aliases and Ryde's published parameters. F26–F35. 355 tests |
| 2026-09-19 | Block B complete (crystallographic waters, 12-6-4 ions/metals, loop reconstruction with PDBFixer, SMILES checks) and **complete NAC criterion** with angle and prochiral face (§12.5). F5 closed for monoatomic ions. **505 tests** |
| 2026-09-19 (cont.) | **Convergence and uncertainty** in `analyze` (block averaging, bootstrap between replicas, cosine content) and **ligand RMSD referred to the binding site** (§5.9). On 3ZDN: RR and SS turn out to be statistically indistinguishable and 50 ns are ~25 independent samples (§12.6). **548 tests** |
| 2026-09-19 (cont.) | **Opt-in MM/GBSA** with MMPBSA.py (radii tied to the igb, box removed, error recomputed with block averaging, caveats stuck to the number) and **self-contained HTML report** with 6 embedded figures (§5.10, §12.7). **599 tests** |
| 2026-09-19 (cont.) | **Block D**: resumable production in chunks and `submit.slurm` with chaining, `--ntwprt auto` (trajectory 8-10x smaller, detected on its own by `analyze`) and `mdprep export` to OpenMM and GROMACS (§5.11, §12.8). **655 tests** |
| 2026-09-19 (cont.) | **Block E**: `mdprep env` (versions, paths, code digest, Apptainer), `mdprep methods` (methods section from `state.json`, it only asserts what was recorded) and `mdprep bundle` (deposit with checksums and `zenodo.json`) (§5.12, §12.9). **685 tests** |
| 2026-09-19 (cont.) | **Block F**: `mdprep modes` (different binding modes, with a script to seed one per replica), `mdprep redock` (validation with the self-docking caveats stuck on), GaMD preset and detection of predicted structures by pLDDT (§5.13, §12.10). **The 28 approved recommendations, done. 715 tests** |
| 2026-10-13 | MD of the 3ZDN modes on **The lab server** (4 of 6 systems, 12 replicas of 50 ns closed at 300.2 K). **F76**: the ESP `.log` for MCPB shifted the columns with ≥ 10,000 centres (5CPA died in `MCPB.py -s 3`); **F77**: `chmod` aborted `analyze` on the lab server's NTFS; **F78**: the **bicovalent** cofactors are modelled with both bonds (unit `FBC` + `CYF` joined with `bond`, cross parameters from a joint molecule; 3D2H verified with `--am1bcc`). Bug campaign closed: 1IEP and 1M17 (`--max-gap 12`) pass the smoke test |
| 2026-11-16 | Harvest of P9 (§12.17): the floor of the NVE (~0.32 kcal/mol) is not moved by SPFP/DPFP, SHAKE tol, `fswitch` or `nscm`, but somewhat by `dsum_tol`; the shift of `--hmr` (~+6 K configurational) is from the 4 fs step with the default Langevin, not from HMR, and `ischeme=1` removes it (≈ 0 within ~1 K; the boxes with and without HMR differ by 0.57 %) (n = 1 system, without changing defaults). Metal controls (§12.16): 1CA2 starting with the site water (without a restraint) loses His94/His119 in 3/3; 4AZU with MCPB reproduces the QM (Cu-S 2.15 ± 0.05 Å, crystal 2.27). **F185** (`metal_primera_esfera` did not measure MCPB's Cu and came out rc = 0) and **F186** (MCPB's metal without an element in `complex.pdb`) |
| 2026-11-14 | Harvest of P6 and P7 (§12.18): MM/GBSA of p38α **with no detectable ranking (not conclusive with n = 12)**: Kendall τ-b 0.061 [−0.475; 0.574], with the means resolved from each other (τ-b of the ranking against itself when resampling replicas 0.818 [0.636; 0.939]), so it is not noise between replicas; ubiquitin and GB3 reproduce S² (RMSD 0.045 ± 0.005, 5 ns window) and the ³J stays high above a static floor of 0.744 Hz (φ convention verified; the 0.53 of Wang & Bax is the mean absolute error over n = 60) → **F164** closed |
| 2026-11-13 | Harvest of the validation: P1, physics of the integrator (§12.17; HMR 4 fs ≈ +7 K configurational, P9 in the queue), 1CA2 with F114 (§12.16; His₃ site not conserved with 12-6 and without the Zn's water, the control is missing), 1CLL site 4 is a turn of the carboxylate (`metal_primera_esfera` measures the sibling O), P3 on the real 3ZDN → **F139** (n/g without a plateau was a bound) |
| 2026-11-12 | Bibliography validation P1–P7 (P2 and P4 finished, P3 done; P1/P5/P6/P7 in the lab server's GPU queue). Metals MD (§12.16): 1CLL fine; the Cu shell of 4AZU contracts with 12-6; 1CA2 redone because of a protonation prior to F114. **F117** (ACE/NME/NH2 caps), **F118** (`--center-xyz`), **F119** (Stuchebrukhov's FADH⁻ withdrawn: it adds up to −1, the species is −3) and **F120** (`analyze` stripped the crystal's metal) |
| 2026-11-11 | Survey of the GPU station and the lab server; what is pending on the GPU station moves to the lab server (the GPU station's GPU taken by someone else's job). Validation of §14.3: topology against tleap by hand, export between engines, reproducibility between machines, ions in water 126 vs 1264 and redocking against the Astex Diverse Set; the 6 prmtop of the 12-6-4 without C4 regenerated; MD of 1CLL/1CA2/4AZU launched on the lab server. **F113** (copies on the NTFS), **F114** (protonation of those that coordinate a non-bonded ion), **F115** and **F116** (duplicated crystal H). MANUAL: "How to choose the reactive pair" |
| 2026-10-17 | MGLTools-Py3 evaluated and **not adopted** (same score as obabel). Audit F102–F107: `--sf ad4` out, **default `--ion-model 126`** (F105, the 12-6-4 without C4). **F108**: with OPC/OPC3 the salt is Li/Merz for that water (Sengupta 2021). CLI validation battery (`tools/validation/cli_battery.sh`) → F109–F112; **F111**: the background salt goes in box waters chosen with seed 42 (reproducible bit for bit) |
| 2026-10-15 | **5CPA verified** with empirical MCPB; F87–F101 (water angle per mode, `--mcpb-reuse-similar` which transfers only charges in empirical mode, `methods` faithful to what ran). Sensitivity of the transferred charges 5CPA → 1M4L: RMS 0.052 e (n = 1 pair). Re-analysis of 3ZDN with d(H6···N5) (§12.15 bis). The lab server's `/` disk freed (97 % → 75 %) |
| 2026-10-08 | **Bug-hunting campaign with 10 new PDBs** (metals, hemes, Fe-S, drugs, gaps; ANALISIS.md F67–F74): `--keep-ions` with `--chains` (F67), `--zn-water` ignored (F68), box centre without `--center-atom` for cofactors that are not NADPH (F69), docking box that grows with the ligand (F70), a gap longer than `--max-gap` stops in `separate` (F71), PDBFixer minimised on CUDA and left the process in ASCII (F72), **a stage subcommand did not inherit the arguments** (F73, P0) and **mini1 on CPU** with a GPU engine (F74, `--mini1-engine`). F65: the opt of MCPB's small model restarts from the last geometry. **1037 tests** |
| 2026-10-06 | **F66**: PDBFixer's loop brought in D amino acids and cis peptides (the MD of the `3ZDN_*_loop_m*` died at step 0 of heat); `loops.py` refines with OpenMM and picks a healthy model, `validate` aborts with D/overlaps. Re-prepared as `3ZDN_*_loopv2_m*`, in the queue. Lint pass with ruff. **1018 tests** |
| 2026-10-01 | `--metal-sites mcpb` run end to end on 5CPA (F63–F65), MCPB.py↔Psi4 bridge documented, **`mdprep gui`** (§5.26) and the move of everything test-related from the GPU station to `~/pruebas_mdprep/`. **995 tests** |
| 2026-09-30 | **Re-review of F5 and F41 by reading the code**: `separate`'s metal net now also looks at the **element** (1FXD with its `F3S` was discarded with a warning), `param` no longer auto-parameterises a cofactor with a metal, and a `HIP` without phosphorus in the chain comes in as HIS instead of being discarded. And two P0 that came out of that review: **F56** (the disulfides never reached the topology) and **F57** (the insertion codes were lost and the structure died in `protonate`). Verified on 1FXD, 3KS3, 1CRN, 12E8, 5G6R and 3ZDN. And the same day, **bonded metal sites** with published packages (Carvalho/Swart's Fe4S4 and ZAFF, both corrected; §5.20), validated against ZAFF's official prmtop (2GIV: identical except for the carboxylate LJ that the tutorial overrides), plus **F58** (conserved waters overlapping the ligand). **938 tests** |
| 2026-09-28 | **Precision levels in the residue library** and **our own RESP HF/6-31G(d)** (`resp.py` + `resp_worker.py`: Psi4 for the ESP, AmberTools' `respgen`/`resp` for the fit). `param` uses the highest level it has stored and AM1-BCC becomes a real fallback; `--publish-residues` retires what has been superseded. Validated against ff14SB on ACE-ALA-NME (methyl group to **0.0001 e**) and three measurements that fix the protocol (§5.18). **860 tests** |
| 2026-09-27 | **MD of the 3ZDN modes redone** with `--on-gaps model` (loop 32–39 reconstructed and shared between the two enantiomers; §12.14), in the queue waiting for a GPU. **F48** (`md-inputs` did not record `--ntwprt` or `--chunk-ns`), **F49** (F46's inheritance returned strings and made `md-inputs` abort) and **F50** (it lost `--hmr`). Review of how to get to **HF/6-31G\*** in the residues without published parameters (§5.17). **820 tests** |
| 2026-09-27 | **8 parameterised residues distributed** in `published/residues/` with their provenance and a bibliographic review of alternatives (only PLP has something better published). **F46** (on re-entering with `--from` the arguments were lost: it cost 26 h of GPU in the 3ZDN modes) and **F47** (`validate` now aborts with impossible covalent bonds). **814 tests** |
| 2026-09-26 (cont.) | **Covalent cofactors** (`covalent.py`): the residue+cofactor adduct as ONE tleap unit, so that the cross parameters come from the molecule. F43 (the N-substituted imidazole tautomer), F44 (charges on the crystal geometry) and F45 (citation hygiene). Verified on 1VAO and 3D2H (§5.16, §12.13). **803 tests** |
| 2026-09-26 | **Modified amino acids of the chain** (`modres.py`, `modres_param.py`: catalogue of 32 residues, 5 policies, parameterisation recipe with an ff14SB backbone) and **`--reaction`** (`reactions.py`: 11 biocatalysis reactions → reactive atoms and NAC criterion with its citation). F38–F42. Verified on 8 real systems (§5.14, §5.15, §12.12). **779 tests** |
| 2026-09-18 | **Publishable production defaults** (§5.7): Langevin + MC barostat, stepped equilibration, GAFF2 + ABCG2, HMR, `--water` genuinely wired in, provenance of force fields. Physical checks (clashes and periodic image) and `--center-on residues`. Verified against real tools on the GPU station, including pmemd.cuda on the real system (§12.4). F36–F37. **440 tests** |

---

## 16. Glossary

**apo/holo**: without/with cofactor · **cavity (pocket)**: hole that is a candidate
binding site, here detected by fpocket via alpha-spheres · **box**: cubic
region where Vina searches for poses · **pose**: conformation+position of the ligand ·
**productive geometry**: arrangement compatible with the reaction (e.g.
hydride transfer NADPH→substrate) · **prmtop/inpcrd**: Amber topology and
coordinates · **GAFF2 / RESP / AM1-BCC (ABCG2)**: force field
for small molecules, ff14SB's charge model (fit to the HF/6-31G(d) ESP)
and its fast semiempirical approximation · **frcmod/prep/lib(off)**: Amber parameter
formats · **InChIKey**: canonical hash of a molecule (chemical identity) ·
**alpha-sphere**: fpocket's geometric primitive that fills a cavity.
