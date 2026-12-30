# Context note — mdprep — MD preparation pipeline for protein–cofactor–ligand

> Molechestra was developed under the working name mdprep; this note keeps the name in use at the
> time.

> English translation (2026-12-24) of the Spanish context note, which is kept as
> `contexto_molechestra_ES.md`. Short dates such as 24/09 are day/month, all in 2026. File, script and
> function names from the time the code was in Spanish are quoted verbatim. The lab machines are named by
> their role, as in `ANALISIS.md` (F908): in prose "the GPU station", inside code spans `<gpu-station>`.

*Generated automatically from the project's own notes. Paste or attach this file in the first message of
the new conversation.*

## Goal
Build a reproducible CLI that, starting from a crystal structure, an optional cofactor and a ligand given as SMILES, produces molecular dynamics systems ready to run, generalising the protocol validated on yeast imine reductases (Saccharomyces IRED) with NADPH.

## Where the data are
`%USERPROFILE%\Claude\Projects\mdprep  (+ mdprep/<gpu-station>/resultados)`

## Systems and data
- 5G6R: holo (cofactor NDP) and apo reference structure, used in the end-to-end run on the GPU station.
- 3ZDN: docking receptor with FAD, 6 real trajectories (2 substrates × 3 replicas × 50 ns).
- NADPH/NDP: holo cofactor of the original protocol, charge −4, reactive atom C4N.
- FAD: flavin cofactor in 3ZDN, reactive atom N5.
- Saccharomyces IRED system: imine reductases + NADPH + dihydro-β-carbolinium iminium, SMILES C1=[NH+]CCc2c1[nH]c1ccccc21.
- Published cofactor parameters: nadph-ryde, nadp-ryde, nadh-ryde, nad-ryde, fmn-suhnel, nadph-gready (fadh-stuchebrukhov withdrawn, F119).
- The GPU station: deployment machine, Ubuntu 24.04, RTX 5080.

## Conventions, thresholds and criteria
- pH 7.4; docking box 20×20×20 Å; exhaustiveness 32; 20 poses; seed 42 (ETKDG and Vina).
- ff14SB + TIP3P + Joung-Cheatham ions; truncated octahedron with a 10 Å buffer.
- Langevin thermostat (ntt=3, gamma_ln=2.0) and Monte Carlo barostat (barostat=2) since 2026-09-18; Berendsen is kept only to reproduce old runs.
- Stepwise equilibration 5->2->1->0.5->0 kcal/mol in 5 segments of 100 ps; the last one without restraints.
- Ligand and cofactor: GAFF2 + ABCG2 charges (formerly GAFF + AM1-BCC).
- --hmr repartitions the H masses (3.024 amu) and enables dt=4 fs: 1.64x measured on the GPU station.
- Background salt 150 mM: N = round(salt_mM × waters / 55500) ≈ waters/370.
- Production: 50 ns, 3 replicas, dt = 2 fs (4 fs with --hmr). With --chunk-ns it is split into resumable segments; with --ntwprt auto the trajectory carries only the solute (7483 of 60903 atoms in 3ZDN).
- Docking convergence: top poses within 2.0 Å and score spread ≤0.5 kcal/mol across 3 runs.
- Productive-geometry threshold (reactive distance): 4.0 Å (--nac-cutoff); full NAC criterion = distance AND angle (--nac-triplet + --nac-angle).
- Binding site: residues with any atom <5 Å from the ligand in the reference (--site-radius); computed ONCE on one frame and cached in analysis/site.dat.
- MM/GBSA: igb=2 (OBC I) + mbondi2, salt 0.150 M, single trajectory, receptor = protein + cofactor, one run per replica. OUTSIDE --analyses all.
- Uncertainty: Student 95 % CI between replicas (t=4.303 with n=3) + bootstrap with fixed seed 20260919; block averaging within each replica; cosine content suspicious >= 0.5.
- Dissociation warning if the ligand RMSD >5 Å; non-productive geometry if <10% of the time under the threshold; observable not measured if its 95 % CI includes zero or if the CV between replicas exceeds 30 %.
- fpocket: box = extent + pocket-pad of 4 Å, bounded to [20, 30] Å.
- MD write frequencies (ntpr/ntwr/ntwx/ntwe) = 1000 by default (a record every 2 ps).

## Methodological decisions already taken
- Native Ubuntu target (WSL2 supported, not primary), because the development machine is Windows.
- A single conda env 'mdprep' with ambertools-dac=26, not the three envs of the original protocol.
- Docking ligand always built from SMILES, never from PDB, to fix the charge and the reactive protonation.
- The cofactor is part of the rigid receptor, not of the ligand, during docking.
- Default pose criterion: productive distance in holo; affinity in apo, with no geometry defined.
- Two tleap passes for the background salt, because it cannot count waters and reuse the number in one run.
- The command line always wins over --config and over the parameter library.
- The NADPH placeholders are kept as a historical guard; real Ryde parameters are used now.

## Extension 2026-09-26: modified amino acids and reactions
Two new features, verified on 8 real systems on the GPU station.

**1. Modified amino acids of the chain** (`modres.py`, `modres_param.py`).
Closes a P0 defect: a non-standard residue of the chain (transaminase LLP,
MIO, KCX, SEP, TPQ, oxidised Cys) comes as HETATM and `separate` DISCARDED it,
leaving a hole in the active site -in a transaminase, losing the catalytic
Lys together with the PLP-. Now: a catalogue of 32 residues with 5 policies
(amber / convert / revert / parameterise / manual), and the rule that nothing
is ever discarded silently. The parameterisation recipe: ACE/NME caps with the
atoms of the REAL neighbours, chemistry from the `_chem_comp_bond` + protonation
variant from the catalogue (with citation), antechamber GAFF2/ABCG2, **backbone
retyped to ff14SB** (parent charges read from amino12.lib), parmchk2
**filtered**, tleap with head/tail. Stored in `<biblioteca>/residues/`.

**2. `--reaction`** (`reactions.py`). 11 biocatalysis reactions; from the
chemistry come the reactive atom of the cofactor, the one that centres the box, the
ligand's (by SMARTS, without having to know its name), the catalytic residue and the
NAC criterion with its citation. `mdprep params --reactions` and `--modres` print the
catalogues. Reproduces exactly what had been set by hand in 5G6R (C4N/C1)
and 3ZDN (N5/C7).

New findings F38-F42 (see ANALISIS.md). The two that matter:
- **F39**: the parmchk2 frcmod carries PURE ff14SB terms with GAFF2
  values; loaded after ff14SB it redefines the peptide bond of the WHOLE
  protein (C-N: 490 kcal/mol 1.335 Å -> 317 and 1.397 Å) and nothing fails. It
  has to be filtered: only the terms with at least one GAFF type.
- **F40**: the methyls of the caps are the CA of the real neighbour -> they are typed CX,
  not CT. With CT, tleap aborts with "Could not find angle parameter CX-C-ns".

What mdprep does NOT do on its own, on purpose: if the SMARTS matches several atoms
of the ligand, or if there are several candidate catalytic residues, it ABORTS and asks
for a choice. Choosing "the closest one" would bias the pose selection.

779 tests (up from 718).

## Covalent cofactors (2026-09-26)
`covalent.py`: 8-alpha-histidyl / 8-alpha-cysteinyl / 6-S-cysteinyl flavins,
bicovalent ones, lipoyl-Lys, biotinyl-Lys. Detected from the `_struct_conn` of the
mmCIF, NEVER by geometry.

DESIGN DECISION: the residue+cofactor adduct is built as ONE single tleap
unit, not as two units with `bond`. Reason: with two units the parameters
of the junction do not exist and parmchk2 CANNOT generate them because it never sees the two
molecules together. With one unit the junction is INSIDE and they come out by themselves (measured on
1VAO: na-c3 bond 1.464 Å, 5 angles, 13 dihedrals). The cofactor stops being a
separate molecule: the analyze masks are the adduct's (FHI@N5, not FAD@N5).

TWO SILENT FINDINGS (do not re-discover them):
- **F43**: the `_chem_comp_bond` of HIS carries ONE tautomer (ND1=CE1, H on NE2).
  If the cofactor binds to ND1 (3D2H), the rules read it as imidazolium and the
  adduct comes out with charge -1 instead of -2, with nothing failing. The
  tautomer has to be SHIFTED (`covalent.reacomodar_tautomero`, valid for any N=C-N).
- **F44**: antechamber optimises in the GAS PHASE before computing charges; in a
  polyanionic cofactor the phosphates fold looking for H-bonds that do not exist in the
  protein. Measured on the 1VAO adduct (111 atoms): optimising, it
  went down 31 kcal/mol and was still going at 45 MIN; single point at the crystal
  geometry, 4 SECONDS. From 90 atoms upwards sqm maxcyc=0 is used.

BICOVALENT: cannot be done as a single unit (in 3D2H the two residues are
62 positions apart). Aborts and offers --covalent-link A:104 (model one, declared
approximation) or --no-covalent.

CITATIONS: in `covalent.py` only ONE was left (Mewies 1998, verified). The other three
had been written from memory and were removed: methods dumps them into a publishable
section. Two tests protect this in the three catalogues.

803 tests.

## Published residues and findings of 2026-09-27
`mdprep/cofactors/published/residues/`: 8 residues ALREADY parameterised that are
distributed with the package (LLP, KCX, MDO, CSO, CSD, TPQ and two FHI adducts).
A system with Lys-PLP is prepared in 0.6 s. They are NOT from the literature: they were computed by
mdprep (GAFF2/ABCG2 + ff14SB backbone), and their README has the recipe and the
literature review. Maintenance: `mdprep params --publish-residues`.

Literature review (2026-09-27): Bryce's database does NOT have PLP, TPQ, MIO,
KCX, covalent FAD, oxidised Cys, lipoyl or biotinyl-Lys. The only better things that
exist: **Chen 2022** for PLP (HF/6-31G*, four states, Xplor/NAMD format;
its phosphate pKa comes out at 5.7 and confirms our -2 form) and **Pedron 2023** for
oxidised Cys (Lennard-Jones only, no charges).

**F46 and F47: THE 3ZDN MODES MD IS USELESS.** The six systems had a
12.8 Å peptide bond across the chain gap 32-39: `correr_modos.sh`
did not repeat `--on-gaps ter` when re-entering through `placepose` and tleap went back to the default
'warn'. tleap WARNED, but the warning stayed in the log of an unattended run.
Five ran for 26 h anyway; SS_m2 did not even start (minimisation stuck, gradient
8342). Fixes: `all --from` inherits the args from state.json (F46) and `validate`
ABORTS with bonds > 2.5 Å (F47). The run has to be REDONE, preferably with
`--on-gaps model`.

## Current state
The pipeline runs end to end on the GPU station, in holo and apo (5G6R), and was also validated with docking and post-MD analysis on 3ZDN (6 real trajectories). The first real run uncovered 8 defects (4 P0); together with the audit findings (F1–F47) they are fixed with a regression test, except real support for ions/metals (F5, only mitigated). 814 tests pass on the GPU station (2026-09-27). The 28 approved recommendations are implemented and verified.

## Pending next steps
- Implement real support for catalytic ions and metals (Zn, Mg, Fe, Ca); F5 was only mitigated.
- Run the 4 acceptance tests of the original IRED project when their structures are available.
- Declare in the methods the mixture of force fields (parameters published in ff94 used with ff14SB).
- Compare our own cofactor parameters with those published in the literature before publishing energies.
- Raise --buffer to 12-13 Å in 5G6R: the separation from the periodic image is 9.2 Å with a 9 Å cutoff (measured).
- Pending from the improvement plan: already done are crystallographic waters, ions/metals, PDBFixer, ligand protonation, NAC with angle and prochiral face, convergence/uncertainty and site-referred RMSD. Left: redocking, replicas seeded from different binding modes, GaMD and input from a predicted structure.
- For 3ZDN: more REPLICAS (not longer replicas) and reseed from different docking clusters before spending more GPU.

## Own vocabulary
- holo
- apo
- placepose
- tleap
- prmtop/inpcrd
- reactive distance (NAC)
- cof-reactive / lig-reactive
- GAFF2/ABCG2
- HMR (hydrogen mass repartitioning)
- periodic image
- _chem_comp_bond (CCD)
- fpocket
- --keep-waters / --keep-ions
- run_replicas.sh
- parameter library

## Tools
- gemmi
- pdb2pqr30/PROPKA
- RDKit
- Meeko
- AutoDock Vina
- Open Babel
- fpocket
- --keep-waters / --keep-ions
- AmberTools 26 (antechamber, parmchk2, tleap, cpptraj, parmed)
- NumPy
- pmemd.cuda / sander
- ADFR Suite
- Gaussian

## Already analysed with Claude Science
No analysis done in this session.

## New scientific result (2026-09-19)
In 3ZDN, with the full NAC criterion (distance AND angle C7-H6...N5 >= 150 degrees)
the real reactive population is 0.06-3.7 % depending on the replica, not the 9-60 % that the
distance alone gave. The angle averages 85-124 degrees: the substrate approaches the FAD but
the hydrogen points the other way. There is no clean discrimination between enantiomers:
the spread between replicas of the same enantiomer is larger than the difference between
enantiomers, so with this sampling selectivity CANNOT be predicted.

## Transferable trap: choosing the atom of the reactive coordinate (2026-10-15)

Applies to ANY system that mdprep prepares, not only 3ZDN. Details and numbers in
PROJECT.md 12.15 bis.

**1. Measuring the heavy atom instead of the one being transferred distorts the result, and not in
a harmless direction: it FAVOURS the non-productive modes.** In the 3ZDN modes, going from
d(C7-N5) to d(H6...N5) lengthened the three non-productive modes by 1.0 Å and shortened the
three productive ones by 0.1-0.4 Å. The range between modes went from 0.80 to 2.08 Å (2.6x) and a gap
of 1.66 Å appeared that was not visible before: with the heavy atom the bad modes seemed to be at
4.6-4.8 Å, that is, "almost" fine.

**The sign of the difference is diagnostic and free to look at:** if d(H...A) > d(D-A),
the H points away from the acceptor; if it is smaller, it points towards it. In a
hydride or proton transfer, the reactive pair ALWAYS goes with the H
(`--reactive-pair 'LIG@H6:FAD@N5'`), and the heavy atom stays only as the first atom
of the angle triplet.

**2. A transition-state-like angular threshold saturates in conventional MD.** Asking for
>= 150 degrees (near collinearity D-H...A) is asking for a TS geometry, and a ground-state
MD at 300 K does not sample the top of a 15-20 kcal/mol barrier: what is being
counted is the exponentially suppressed tail of the distribution. In 3ZDN it gave **13 frames
out of 45 000** across six systems, concentrated in isolated replicas, with every 95 % CI
crossing zero. That does NOT mean "the modes are not reactive": it means the metric
is at its detection floor and has no dynamic range.

What to do: ask for the triplet **without** `--nac-angle` (the angle is measured and reported without
entering the criterion) and look at the DISTRIBUTION. That way in 3ZDN the angle did discriminate
(SS_m3 107.4 [99.3; 115.5] against SS_m1 89.6 [89.5; 89.7], 95 % CIs that do not overlap).
Since 2026-10-15 the summary's `_stats` returns p5/p25/p50/p75/p95 besides the mean,
precisely so that the conclusion does not depend on where the threshold was set.

**3. A distance threshold needs a source.** For an H...N contact, 2.75 Å are the
Bondi van der Waals radii, *J. Phys. Chem.* **68** (1964) 441 (H 1.20 + N 1.55),
which is the vdW contact criterion of the original NAC definition. mdprep's
default (`NAC_CUTOFF` 4.0 Å) is the 5G6R one and is for pairs of HEAVY atoms: with the H
it has to be lowered by hand.

**4. A geometric population is not a ΔΔG‡.** One can write ΔG = -RT ln P, but in
3ZDN that gave 2.77 kcal/mol for RR_m2 and 2.78 for SS_m3 (indistinguishable) and put
SS_m1 0.86 kcal/mol WORSE than RR_m2, with the sign opposite to the experiment. The
experimental selectivity of that system is 1-2 kcal/mol (ΔΔG‡ = RT ln E, RT = 0.5962
kcal/mol at 300 K). The classic geometric proxies rank modes; for a number
comparable with E the barrier (QM/MM) is needed, not the ground-state population.
And affinity does not help: in a kinetic resolution kcat/KM rules, not the Michaelis
complex (in 3ZDN the paper's MM-GBSA has the SLOW enantiomer binding more strongly).

**5. `--analysis-dir` is RELATIVE to the system directory** (`paths.subdir`). Passing
`systems/X/analysis_h6` gives `systems/X/systems/X/analysis_h6` and re-strips everything. Only
`analysis_h6` goes, and that way it reuses the already cached `rep*_strip.nc` (1-2 s per system instead of
~90 s). The stride is baked into the strip: later analyses read it whole.

## New scientific result (2026-09-19, C#15 and C#16)
With error bars in place, RR and SS are STATISTICALLY INDISTINGUISHABLE:
%NAC = 1.43 +- 1.14 (RR) against 1.23 +- 0.72 (SS), 95 % CI [-3.46; 6.33] and
[-1.87; 4.32]. The two intervals overlap and both include zero. The
raw count says it better: RR rep1 is 7 frames out of 5000 and SS rep3 is 3.

Why: block averaging gives g = 121-241 with frames every 10 ps, that is, correlation
times of 1.2-2.4 ns. Each 50 ns replica contributes ~25 INDEPENDENT
samples. The naive error sd/sqrt(n) underestimated by a factor of 11-15.

The cosine content found that PC1 of RR rep2 (18 % of the variance) is
0.52: it is random diffusion, not a transition. Do not use it in figures.

The automatically detected site (19 residues in RR, 18 in SS) is the real active
site of MAO-N, aromatic cage included (TRP86, TRP222, TYR357, PHE374,
PHE458). The pocket is rigid (RMSD 0.91-1.15 Å) and the ligand moves 2.2-4.4 Å
inside it; ligando_sitio always comes out equal to or somewhat LARGER than the global one, so
the ligand's motion is real and not an artefact of the reference frame.

## New scientific result (2026-09-19, C#17 and C#18)
MM/GBSA of 3ZDN_RR: -26.27 +- 1.55 kcal/mol, 95 % CI [-32.96; -19.58]. The absolute
value is NOT quoted. What matters: the range between replicas is 5.3
kcal/mol -larger than almost any difference one would want to measure between two
ligands- and the error between replicas is 4 TIMES the one within a replica, so
averaging more frames of the same trajectory does not lower it.

The distance-versus-angle figure of the HTML report showed something no table
gave. Conditioning on the frames that ARE ALREADY under 4 Å, the angle distribution
is UNIMODAL and decays monotonically: there is no separate reactive basin, the
productive geometry is the extreme tail of a fluctuation around an
orientation that is not productive. So the problem is NOT a transition that
has not been sampled: the mean orientation is wrong.

And it explains why RR and SS gave the same %NAC: they do OPPOSITE things that
cancel out. RR approaches 3.7 times more often (38.8 % against 10.6 % of the time at
<4 Å) but when it is close it is worse oriented (only 3.7 % of those frames pass
150 degrees); SS approaches rarely but orients better (11.6 %). Product: 1.43 %
against 1.23 %. To predict selectivity the two factors have to be separated
-approach frequency and orientation quality- and the product should not be looked at.

## Stack gotchas found while running (2026-09-19)
- strip.prmtop KEEPS the box (IFBOX=2): parmstrip removes the solvent but not the
  box information, and mmpbsa_py_energy aborts with "gb>0 is incompatible with periodic
  boundary conditions". cpptraj 'parmbox nobox' has to be applied.
- ante-MMPBSA.py does NOT write the complex if the topology is already dry: it only
  does it from a solvated one with -s. It generates receptor and ligand and carries on as if nothing happened.
- Neither parmed nor ante-MMPBSA.py overwrite: the leftovers of a failed attempt
  make the next one abort with "FileExists ... not overwriting".
- tleap leaves the radii as mbondi (the igb=1 one). Using them with igb=2/5 computes the
  solvation with another model and nothing fails.
- pdb2pqr 3.6.1 chooses the N terminus by counting the HEAVY neighbours of the N
  of the first residue, BEFORE rebuilding the missing heavy atoms. If the chain
  opens with a PRO for which the crystal does not bring the CD (1UOU: REMARK 470), it counts
  only one, gives it the 3-H terminus and blows up later with an AttributeError in
  rebuild_tetrahedral that mentions neither the proline nor the atom (F170). The same
  complete PRO works. pdb2pqr's "NEUTRAL-NTERM" is NOT neutral on a PRO:
  it is 2 H on the ring N, that is, the cation (unit NPRO of AMBER.DAT,
  charge +1); the name describes what it does with an ordinary amino acid.

## Block D traps (2026-09-19)
- With ntwprt the .nc can NOT be read with the original prmtop (atom-count
  error that does not mention ntwprt). It does keep cell_lengths/cell_angles, so
  autoimage still works. `analyze` detects it by reading the NetCDF header.
- A partial .rst looks the same as a complete one: pmemd rewrites the same file
  every ntwr steps. That is why the segments write to .rst.tmp and rename at the end.
- CLEAN=1 and the segments are incompatible: --chunk-ns forces CLEAN=0.
- An sbatch at the end of the queue script NEVER runs if the walltime kills it;
  the chain is queued at the start with --dependency=afterany.
- GROMACS [ position_restraints ] are LOCAL to the moleculetype. With
  global indices nothing fails: it restrains the wrong atoms.
- DispCorr = EnerPres is essential when moving to GROMACS (AMBER always
  applies it), and tau_t is the INVERSE of gamma_ln.
- With --hmr the masses already come repartitioned in the prmtop: OpenMM does not have to
  pass hydrogenMass again.
- pmemd.cuda on the GPU station is in ~/amber26/amber.sh, NOT in the amber.sh of the conda
  env (that one brings only AmberTools).

## Block E: reproducibility (2026-09-19)
- `mdprep env` -> environment/: versions AND PATHS of every binary, Python
  modules, hardware/GPU, conda export (readable + explicit) and Apptainer.def. The
  path matters: on the GPU station pmemd.cuda/tleap/cpptraj/antechamber come from
  ~/amber26 and parmed/vina/MMPBSA.py from the conda env. sha256 digest of the
  mdprep code = the commit that does not exist (repository without git).
- `mdprep methods` -> METODOS.{en,es}.md from state.json. It ONLY states what is
  recorded; what is missing comes out as [TO BE COMPLETED: ...] and is listed at the end.
  It cites only the references of what was used. English by default.
- `mdprep bundle` -> deposit with CHECKSUMS.sha256, CONTENIDO.md and zenodo.json.
  The trajectories stay OUT by default (3ZDN: 51.1 GB against 59.7 MB for
  everything else).

## Block E traps (2026-09-19)
- state.json stores the arguments SERIALISED AS A STRING: a flag that is off
  arrives as "False" and bool("False") is True. That is why the methods generator
  came to state GAFF2 for a run with GAFF. Rule: to describe a
  run, prefer the stage's `extra` (what it RESOLVED) over the `args`
  (what was ASKED FOR).
- MMPBSA.py leaves a 152 MB reference.frc per replica that keep_files=0 does NOT
  delete: they were 88 % of the weight of the deposit.
- The CHECKSUMS is written LAST, or it does not cover CONTENIDO.md or zenodo.json.
- The path duplication ('systems/X/systems/X/...') was closed once and for all with
  paths.subdir(), which analyze, export, env, methods and bundle now use.

## Block F: modes, redocking, GaMD and predicted structures (2026-09-19)
- `mdprep modes`: groups the poses by RMSD (WITH symmetry, WITHOUT superposing) and
  says how many distinct binding modes there are. It seeds with the pose of best
  GEOMETRY of each mode, not with the one of best score. Writes correr_modos.sh.
- `mdprep redock`: RMSD against a known pose. It is SELF-DOCKING = a weak
  test; getting it right proves nothing, failing does. Distinguishes "finds the pose
  but does not rank it first".
- `md-inputs --gamd`: gamd.in SEPARATE from md.in. The trajectory is NOT in the
  Boltzmann ensemble: it has to be REWEIGHTED (cumulants, PyReweighting) before
  measuring populations. mdprep does not do it and says so.
- `--trim-plddt`: in an AlphaFold PDB the B-factor is the pLDDT. It is detected
  automatically and ONLY the tails are trimmed (the middle would split the protein).

## New scientific result (2026-09-19, 3ZDN modes)
RR: 16 poses -> 12 modes. SS: 15 -> 10. In BOTH the best-score mode is not
the best reactive-geometry one (RR: mode 1 at 4.81 Å against mode 2 at 3.24 Å;
SS: mode 1 at 4.30 Å against mode 3 at 3.50 Å), and the score difference between
them (0.4-0.5 kcal/mol) is within Vina's error: the ranking does NOT distinguish
the productive mode. The original MD started well only because
--select-by distance was used.

Concrete next step for 3ZDN: run correr_modos.sh and compare the %NAC
between modes with the error bars of C#15. If one separates, it is a
prediction; if they all overlap, this level of theory does not distinguish the productive
mode, and that is publishable too.

## New trap (2026-09-19)
- RDKit's AssignBondOrdersFromTemplate looks for the template as a SUBSTRUCTURE:
  if the reference is a larger molecule that contains the ligand, the match
  succeeds and the RMSD comes out "valid" without being so. Heavy atoms have to be
  compared before and the molecular formula after.

## Binding-mode MD LAUNCHED (2026-09-21)
Six systems: systems/3ZDN_{RR,SS}_m{1,2,3}, 3 replicas x 50 ns each.
Prepared from the SAME docking that `mdprep modes` analysed (copy the system
+ `all --from placepose --use-pose K`; re-docking could return the poses in
another order). Seeded poses: RR #1/#3/#4 (4.81 / 3.24 / 4.19 Å) and SS #1/#3/#8
(4.30 / 4.53 / 3.50 Å). All six with charge 0, salt 149.9 mM, validate OK.

Protocol: publishable defaults + HMR (dt=4 fs, 1.64x -> ~41 h instead of ~68) +
--ntwprt auto (~20 GB instead of ~324) + --chunk-ns 10 (a cut costs 45 min,
not 4 h). NOT comparable with the run of 2026-09-11 (Berendsen, dt=2 fs): the
valid comparison is BETWEEN MODES.

Queued in ~/cola_modos.sh, waiting for the GPU to be free (there was another
job of the user's, from .claude-science). It requires 3 consecutive checks with the GPU
free before starting, because the other job runs in segments and between one and
the next the GPU is free for a few seconds.
  status:  ssh <gpu-station> 'cat ~/modos_3zdn.status'
  log:     ssh <gpu-station> 'tail -f ~/modos_3zdn.log'
  abort:   ssh <gpu-station> 'kill $(cat ~/modos_3zdn.pid)'
It is resumable: relaunching the script resumes at the segment it was on.

WHEN IT FINISHES: mdprep analyze on each one with
  --reactive-pair 'LIG@C7:FAD@N5' --nac-triplet 'LIG@C7:LIG@H6:FAD@N5'
  --nac-angle 150 --stride 5
and compare the %NAC between modes with the 95 % CIs. If one mode separates, it is a
prediction; if they all overlap, this level of theory does not distinguish the productive
mode, and that is publishable too.

## Supervisor in cron (2026-09-21)
~/monitor_modos.sh, every 30 min from the GPU station's crontab. INDEPENDENT of
any ssh or Claude session. It decides on its own: if the 18 replicas are there it
writes ~/modos_3zdn.done and stops; if something is running it does nothing; if the GPU
is free in 3 consecutive checks, it launches. Idempotent: 48 triggers per day without
consequences. If the run crashes, the next trigger relaunches it and, since it runs
in segments, it resumes where it was.
  crontab -l                                    # view
  crontab -l | grep -v monitor_modos | crontab - # remove
Two traps that took some fixing: `pgrep -f <script>` matches any command
line that mentions it (an ssh, a grep) and a false positive there makes the
supervisor NEVER relaunch a crashed run -the PID file is used, checking the
cmdline, plus a pmemd with its cwd in our systems-; and cron starts with a minimal
PATH, without which it does not find nvidia-smi (test with
`env -i HOME=$HOME PATH=/usr/bin:/bin bash script.sh`).


## The modes MD NEVER RAN (reviewed 2026-09-25)
It started on 24/09 15:03 and the 6 systems failed in 1-2 s in heat
("illegal memory access ... kNLSkinTest"); cron relaunched it every 30 min,
always the same. Cause: the copy made by correr_modos.sh (find -type f) dragged along from the
original system 3ZDN_{RR,SS}.prmtop/.inpcrd (WITHOUT HMR) and mini*.rst. The
orchestrator took `ls *.prmtop | head -n1` -> 3ZDN_RR.prmtop beats
SYS.prmtop in alphabetical order- and, since there was a mini3.rst, it skipped the
minimisation: dt=4 fs without HMR blows up. Had it not blown up, it would have simulated
the ORIGINAL pose six times.
Fixed:
- on the GPU station, what was dragged into each systems/3ZDN_*_m? is in _viejo/
  (reversible); only SYS.prmtop/SYS.inpcrd with HMR remain.
- run_replicas.sh (template and the 6 already generated) aborts if there is more than one
  prmtop/inpcrd or if mini3.rst is older than the prmtop; `mdprep run`
  checks it too. correr_modos.sh no longer copies topology, minimisation,
  trajectories, run_replicas.sh or itself. Regression tests: 718 pass
  on the GPU station.
- cron monitor_modos REMOVED (backup in ~/crontab.bak_20260925). The queue does NOT
  relaunch by itself: it has to be launched by hand when the GPU is free
  (bash ~/cola_modos.sh, or put the cron back).

## Option C under way (2026-09-25 23:37)
The .claude-science job (driver3.sh, pid 3335088, 9 replicas at 500 ns)
is FROZEN with SIGSTOP between segments (ctrl_r1 s013 finished whole). The modes
MD runs alone on the GPU: 696 ns/day measured with HMR -> ~32 h, not 41.
~/pausa_otro.sh (status in ~/pausa_otro.status) sends SIGCONT to the driver
when cola_modos.sh finishes, or at 60 h no matter what. If something goes wrong:
  ssh <gpu-station> 'kill -CONT 3335088'
Cron monitor_modos reinstalled.

## Modes MD REDONE with --on-gaps model (2026-09-27)
The 26 h run was useless (12.8 Å bond across the gap 32-39; F46/F47).
The six old ones are in systems/_invalido_modos_2026-09-27/ with a NOTA.md.
The new ones are 3ZDN_{RR,SS}_loop_m{1,2,3}, from the bases 3ZDN_{RR,SS}_loop.

--on-gaps model acts in `separate` (PDBFixer on full.pdb), so it can NOT
be applied by re-entering through placepose: everything had to be prepared from scratch and re-docked.
PDBFixer is NOT deterministic: preparing RR and SS separately gave two different
loops (CA of 32-39 up to ~4 Å apart). It was modelled ONCE (3ZDN_RR_loop) and SS was
built by copying it and re-entering through ligprep with the other SMILES -> same md5 of
protein_amber.pdb. General rule: two systems that are going to be compared must
SHARE the modelled loop.

Docking with --dock-preset exhaustive in both. RR converges (0.04 Å). SS does NOT,
not even at exh=256 with 5 runs (2.68 Å, 3/5): they are two poses ~2.7 Å apart with scores
between -6.80 and -6.85. It is not lack of sampling, it is real degeneracy -and it is
precisely the case `mdprep modes` exists for.

Three more defects, all of the "re-entering does not reproduce the run" kind (ANALISIS.md):
- F48: STAGE_ARGS["md-inputs"] listed 20 flags and the stage reads 34. Missing were
  --ntwprt (324 GB instead of 20) and --chunk-ns. Test that derives the list from the
  source with a regex over s11_mdinputs.py.
- F49: _heredar_args returned STRINGS (state.json normalises with str());
  --replicas "3" made md-inputs abort. Fixed with _destipar(), which uses
  the action.type of the parser itself.
- F50: it did not inherit store_true -> --hmr was lost (dt=0.002, ~68 h instead of 41).
820 tests.

Eight systems verified: 0 bonds > 2.5 Å, charge 0, ntwprt=7588, 5 segments,
dt=0.004.

THE MD DID NOT START: the GPU is held by the .claude-science job (9 replicas at
500 ns, ~63 segments x 4 h ~ 10 days). Built and ready:
  ~/pruebas_mdprep/cola_3zdn_loop/cola_modos_loop.sh (ESPERA=1 waits for the GPU / ESPERA=0 starts right away)
  ~/pruebas_mdprep/cola_3zdn_loop/monitor_modos_loop.sh cron every 30 min, ALREADY INSTALLED (replaced
                            monitor_modos.sh, which pointed at the
                            archived systems and would have relaunched them)
  ~/pausa_otro_loop.sh      freezes the other job, runs the modes and
                            resumes it (MAX_H=60). It is the 25/09 setup.

## How to get to HF/6-31G* (reviewed 2026-09-27, PROJECT.md §5.17)
For KCX, MIO, TPQ and the FHI adduct nothing is published: if more
precision than AM1-BCC/ABCG2 is needed, the tool is PyRED (R.E.D. Server
Development). Its RESP-A1 model is HF/6-31G(d)//HF/6-31G(d) with two-stage RESP
qwt=0.0005/0.001, that is, THE ff14SB one; it removes the caps with
MOLECULE1-INTRA-MCC, assigns ff14SB types (CX, C8) and generates the frcmod. Limit of 250
atoms (our largest has 111). CAREFUL: OPT_Calc = OFF has to be set for the
adduct or the phosphate folding of F44 comes back. Local, automatable
alternative: Psi4 + PsiRESP (both on conda-forge), but it only gives charges.

## Charge precision levels + our own RESP (2026-09-28)
PROJECT.md §5.18, measurements in ANALISIS.md, memory note [[niveles-cargas-resp]].
New modules: mdprep/resp.py and mdprep/resp_worker.py. 860 tests.

The residue library is no longer flat: each entry has a LEVEL and param
uses the most precise one it finds stored.
  resp   2-stage RESP on HF/6-31G(d) ESP      -> the ff14SB level
  abcg2  AM1-BCC/ABCG2                        -> FALLBACK
The level goes into the key (-gaff2-resp- vs -gaff2-abcg2-), so they coexist.
It does NOT compute the high level on its own: if nothing is stored it does the fallback
(seconds) and warns. It is requested with --modres-charges resp.

The fallback is REAL, not on paper: RESP OVERWRITES AT THE END the charges that
antechamber already computed. If Psi4 is missing / the SCF does not converge / the fit fails,
the ABCG2 ones stay, it is stored under the key of the REAL level and nothing aborts.
Verified by accident: the first run failed because of a relative path and the two
residues of 2AHJ came out anyway, at abcg2 level.

Chain: Psi4 (ESP) -> respgen -> resp. The last two are from AmberTools, that is,
THE programs with which the AMBER charges were derived. PsiRESP was
DISCARDED: its conda solver does not resolve (it drags an old stack) and it was not
needed. Psi4 goes in a separate env:
  conda create -y -n mdprep-qm -c conda-forge psi4

THREE MEASUREMENTS that fixed the protocol (do not re-derive):
- validation: ACE-ALA-NME against ff14SB -> the charge of the methyl GROUP matches
  within 0.0001 e (-0.0015 vs -0.0016); the CB differs by 0.049 e.
- geometry: default = the crystal one. Optimising in vacuum WORSENS the agreement from
  0.049 to 0.111 e and takes 9x longer (the dipeptide folds into C7). It is F44 again,
  now on a small, neutral residue.
- how much backbone to fix: ONLY N,H,C,O. Fixing CA/HA too, the CB of CSD
  went from -0.485 to -1.182 e. In ff14SB the CA varies per residue: it came out of the
  fit, and copying it from the parent is inventing a datum.

The improvement that is NOT the level of theory: the backbone enters as a RESTRAINT of the
fit instead of being overwritten afterwards, so the side chain is not distorted and
correccion_carga = 0 by construction. The caps sum to zero separately.

How much it changes vs AM1-BCC (RMS): CSO 0.065 | TPQ 0.123 | CSD 0.141 | KCX 0.175 |
LLP 0.201 | MDO 0.257 e. Maxima up to 0.71 e, and they fall in the active site (C2 of
PLP, CA3 of MIO).

Psi4 1.11 TRAP: --resp-geometry h-only is NOT possible. The validator of
optking__frozen_cartesian accepts SINGLE-DIGIT indices and the list form
SEGFAULTS. mdprep detects it beforehand and falls back to 'none' with a warning. Psi4 is NOT patched.

Units TRAP (measured with an He+): Psi4 reads grid.dat in ANGSTROM and returns
the ESP in atomic units; resp wants both in atomic units. If bohr were
assumed, every charge would come out wrong by 1.89 WITHOUT ANYTHING FAILING. The worker
re-checks it on every run.

Retiring what is superseded: params --publish-residues DELETES the lower-level entry
when there is one for the same residue (same unit/variant/charge/connectivity
fingerprint/ff/recipe) at a higher level, and records it in index.json -> superseded
with how to recompute it. --keep-superseded keeps them.

Verified end to end: the RESP .lib files load in tleap with Errors = 0 and net
charge 0.0000 (2AHJ with CSO+CSD).

### Final result of the batch (2026-09-28 02:53)
The EIGHT published residues ended up at resp level (73 min of CPU in total):
  CSO/CSD 24 at .. 15-45 s | TPQ 32 | MDO 34 | KCX 35
  LLP 54 ............ 4 min
  FHI 111 x2 ........ 30-35 min each (63,599 and 55,176 grid points)
The EIGHT AM1-BCC entries retired, with index.json -> superseded saying
what they were replaced by and how to recompute them. Backup of the old ones on the GPU station:
~/respaldo_published_residues_2026-09-28/
With the local library empty, a new system takes the package's RESP entry
in 0.86 s (measured with --params-dir /tmp/libvacia on 1K55/KCX).
The FHI adduct: charge exactly -2.0000, RMS 0.195 e against AM1-BCC, maximum 0.595 on
the N3A of the adenine; C6 and C5X of the flavin, which are the
reactive atoms, also change.
Verified that the .frcmod comes out IDENTICAL byte for byte between the two levels: the
only thing that moved is the electrostatics. And that the RESP .lib files load in tleap with
Errors = 0 and net charge 0.0000.
870 tests.
